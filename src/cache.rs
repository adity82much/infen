//! Contiguous, transactional key/value cache storage.
//!
//! Keys and values are stored separately in logical
//! `[layer, position, kv_head, head_dim]` order.  A [`KvCacheReservation`]
//! exposes a suffix for a model invocation to populate, but that suffix does
//! not become visible through ordinary cache reads until the reservation is
//! committed.

use std::mem::size_of;

use crate::error::{Error, Result};

/// An owned f32 key/value cache for one inference session.
#[derive(Debug)]
pub(crate) struct KvCache {
    keys: Vec<f32>,
    values: Vec<f32>,
    layers: usize,
    capacity: usize,
    kv_heads: usize,
    head_dim: usize,
    position_width: usize,
    layer_width: usize,
    committed_len: usize,
}

impl KvCache {
    /// Allocate an initialized cache with the supplied fixed dimensions.
    pub(crate) fn new(
        layers: usize,
        capacity: usize,
        kv_heads: usize,
        head_dim: usize,
    ) -> Result<Self> {
        if layers == 0 || capacity == 0 || kv_heads == 0 || head_dim == 0 {
            return Err(Error::InvalidConfig(format!(
                "KV cache dimensions must be nonzero, got \
                 [{layers}, {capacity}, {kv_heads}, {head_dim}]"
            )));
        }

        let position_width = kv_heads.checked_mul(head_dim).ok_or_else(|| {
            Error::InvalidConfig("KV cache position width overflows usize".into())
        })?;
        let layer_width = capacity.checked_mul(position_width).ok_or_else(|| {
            Error::InvalidConfig("KV cache layer width overflows usize".into())
        })?;
        let elements = layers.checked_mul(layer_width).ok_or_else(|| {
            Error::InvalidConfig("KV cache element count overflows usize".into())
        })?;
        let bytes_per_buffer = elements.checked_mul(size_of::<f32>()).ok_or_else(|| {
            Error::InvalidConfig("KV cache byte count overflows usize".into())
        })?;
        bytes_per_buffer.checked_mul(2).ok_or_else(|| {
            Error::InvalidConfig("combined K/V cache byte count overflows usize".into())
        })?;

        let keys = allocate_zeroed(elements, "key")?;
        let values = allocate_zeroed(elements, "value")?;
        Ok(Self {
            keys,
            values,
            layers,
            capacity,
            kv_heads,
            head_dim,
            position_width,
            layer_width,
            committed_len: 0,
        })
    }

    pub(crate) fn layers(&self) -> usize {
        self.layers
    }

    pub(crate) fn capacity(&self) -> usize {
        self.capacity
    }

    pub(crate) fn kv_heads(&self) -> usize {
        self.kv_heads
    }

    pub(crate) fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// Number of positions visible to ordinary readers.
    pub(crate) fn len(&self) -> usize {
        self.committed_len
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.committed_len == 0
    }

    pub(crate) fn remaining_capacity(&self) -> usize {
        self.capacity - self.committed_len
    }

    /// Return all committed keys for `layer`, flattened as
    /// `[position, kv_head, head_dim]`.
    pub(crate) fn layer_keys(&self, layer: usize) -> Result<&[f32]> {
        let range = self.layer_prefix_range(layer, self.committed_len)?;
        Ok(&self.keys[range])
    }

    /// Return all committed values for `layer`, flattened as
    /// `[position, kv_head, head_dim]`.
    pub(crate) fn layer_values(&self, layer: usize) -> Result<&[f32]> {
        let range = self.layer_prefix_range(layer, self.committed_len)?;
        Ok(&self.values[range])
    }

    /// Return one committed key position, flattened as `[kv_head, head_dim]`.
    pub(crate) fn key(&self, layer: usize, position: usize) -> Result<&[f32]> {
        let range = self.position_range(layer, position, self.committed_len)?;
        Ok(&self.keys[range])
    }

    /// Return one committed value position, flattened as `[kv_head, head_dim]`.
    pub(crate) fn value(&self, layer: usize, position: usize) -> Result<&[f32]> {
        let range = self.position_range(layer, position, self.committed_len)?;
        Ok(&self.values[range])
    }

    /// Reserve `additional` positions beginning at the committed length.
    ///
    /// Dropping the returned guard leaves the committed length unchanged.
    pub(crate) fn reserve(&mut self, additional: usize) -> Result<KvCacheReservation<'_>> {
        let start = self.committed_len;
        let end = start.checked_add(additional).ok_or(Error::CapacityExceeded {
            requested: usize::MAX,
            available: self.capacity,
        })?;
        if end > self.capacity {
            return Err(Error::CapacityExceeded {
                requested: end,
                available: self.capacity,
            });
        }
        Ok(KvCacheReservation {
            cache: self,
            start,
            end,
        })
    }

    /// Hide every position without reallocating or clearing retained storage.
    pub(crate) fn reset(&mut self) {
        self.committed_len = 0;
    }

    /// Hide positions at and after `new_len`.
    pub(crate) fn truncate(&mut self, new_len: usize) -> Result<()> {
        if new_len > self.committed_len {
            return Err(Error::InvalidState(format!(
                "cannot extend KV cache from {} to {new_len} with truncate",
                self.committed_len
            )));
        }
        self.committed_len = new_len;
        Ok(())
    }

    fn layer_prefix_range(&self, layer: usize, end: usize) -> Result<std::ops::Range<usize>> {
        if layer >= self.layers {
            return Err(Error::InvalidState(format!(
                "KV cache layer {layer} is outside 0..{}",
                self.layers
            )));
        }
        if end > self.capacity {
            return Err(Error::InvalidState(format!(
                "KV cache prefix end {end} exceeds capacity {}",
                self.capacity
            )));
        }
        let start = layer.checked_mul(self.layer_width).ok_or_else(|| {
            Error::InvalidState("KV cache layer offset overflows usize".into())
        })?;
        let count = end.checked_mul(self.position_width).ok_or_else(|| {
            Error::InvalidState("KV cache prefix width overflows usize".into())
        })?;
        let stop = start.checked_add(count).ok_or_else(|| {
            Error::InvalidState("KV cache prefix range overflows usize".into())
        })?;
        if stop > self.keys.len() {
            return Err(Error::InvalidState("KV cache prefix range exceeds storage".into()));
        }
        Ok(start..stop)
    }

    fn candidate_range(
        &self,
        layer: usize,
        start_position: usize,
        end_position: usize,
    ) -> Result<std::ops::Range<usize>> {
        let prefix = self.layer_prefix_range(layer, end_position)?;
        let offset = start_position
            .checked_mul(self.position_width)
            .and_then(|value| prefix.start.checked_add(value))
            .ok_or_else(|| {
                Error::InvalidState("KV cache candidate offset overflows usize".into())
            })?;
        if offset > prefix.end {
            return Err(Error::InvalidState("invalid KV cache candidate range".into()));
        }
        Ok(offset..prefix.end)
    }

    fn position_range(
        &self,
        layer: usize,
        position: usize,
        visible_end: usize,
    ) -> Result<std::ops::Range<usize>> {
        if position >= visible_end {
            return Err(Error::InvalidState(format!(
                "KV cache position {position} is outside visible prefix 0..{visible_end}"
            )));
        }
        let prefix = self.layer_prefix_range(layer, visible_end)?;
        let offset = position
            .checked_mul(self.position_width)
            .and_then(|value| prefix.start.checked_add(value))
            .ok_or_else(|| Error::InvalidState("KV cache position offset overflows usize".into()))?;
        let end = offset.checked_add(self.position_width).ok_or_else(|| {
            Error::InvalidState("KV cache position range overflows usize".into())
        })?;
        if end > prefix.end {
            return Err(Error::InvalidState(
                "KV cache position range exceeds prefix".into(),
            ));
        }
        Ok(offset..end)
    }
}

/// A write transaction for the suffix `[start_position, end_position)`.
///
/// Candidate reads include both the old committed prefix and the reservation,
/// which permits causal attention within a multi-token prefill chunk. Ordinary
/// [`KvCache`] reads remain limited to the old prefix until [`Self::commit`].
#[derive(Debug)]
pub(crate) struct KvCacheReservation<'a> {
    cache: &'a mut KvCache,
    start: usize,
    end: usize,
}

impl KvCacheReservation<'_> {
    pub(crate) fn start_position(&self) -> usize {
        self.start
    }

    pub(crate) fn end_position(&self) -> usize {
        self.end
    }

    pub(crate) fn len(&self) -> usize {
        self.end - self.start
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.start == self.end
    }

    /// Read the candidate key prefix through `end_position` for one layer.
    pub(crate) fn layer_keys(&self, layer: usize) -> Result<&[f32]> {
        let range = self.cache.layer_prefix_range(layer, self.end)?;
        Ok(&self.cache.keys[range])
    }

    /// Read the candidate value prefix through `end_position` for one layer.
    pub(crate) fn layer_values(&self, layer: usize) -> Result<&[f32]> {
        let range = self.cache.layer_prefix_range(layer, self.end)?;
        Ok(&self.cache.values[range])
    }

    /// Mutably expose this reservation's K and V suffix for one layer.
    ///
    /// Both returned slices have layout `[new_position, kv_head, head_dim]`.
    pub(crate) fn layer_candidate_mut(
        &mut self,
        layer: usize,
    ) -> Result<(&mut [f32], &mut [f32])> {
        let range = self.cache.candidate_range(layer, self.start, self.end)?;
        Ok((
            &mut self.cache.keys[range.clone()],
            &mut self.cache.values[range],
        ))
    }

    /// Return one candidate-visible key position.
    pub(crate) fn key(&self, layer: usize, position: usize) -> Result<&[f32]> {
        let range = self.cache.position_range(layer, position, self.end)?;
        Ok(&self.cache.keys[range])
    }

    /// Return one candidate-visible value position.
    pub(crate) fn value(&self, layer: usize, position: usize) -> Result<&[f32]> {
        let range = self.cache.position_range(layer, position, self.end)?;
        Ok(&self.cache.values[range])
    }

    /// Overwrite one position in the reserved suffix.
    ///
    /// Shape and position checks occur before either K or V is modified.
    pub(crate) fn write_position(
        &mut self,
        layer: usize,
        position: usize,
        key: &[f32],
        value: &[f32],
    ) -> Result<()> {
        if position < self.start || position >= self.end {
            return Err(Error::InvalidState(format!(
                "KV cache write position {position} is outside reservation {}..{}",
                self.start, self.end
            )));
        }
        let expected = self.cache.position_width;
        if key.len() != expected || value.len() != expected {
            return Err(Error::InvalidTensor(format!(
                "KV cache position requires {expected} key and value elements, got {} and {}",
                key.len(),
                value.len()
            )));
        }
        let range = self.cache.position_range(layer, position, self.end)?;
        self.cache.keys[range.clone()].copy_from_slice(key);
        self.cache.values[range].copy_from_slice(value);
        Ok(())
    }

    /// Publish the candidate suffix atomically with respect to safe cache APIs.
    pub(crate) fn commit(self) {
        self.cache.committed_len = self.end;
    }
}

fn allocate_zeroed(elements: usize, name: &str) -> Result<Vec<f32>> {
    let mut buffer = Vec::new();
    buffer.try_reserve_exact(elements).map_err(|error| {
        Error::InvalidConfig(format!(
            "cannot allocate {elements} f32 elements for KV {name} cache: {error}"
        ))
    })?;
    buffer.resize(elements, 0.0);
    Ok(buffer)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cache() -> KvCache {
        KvCache::new(2, 3, 2, 2).unwrap()
    }

    #[test]
    fn stores_layer_position_head_dim_layout() {
        let mut cache = cache();
        let mut reservation = cache.reserve(2).unwrap();
        for layer in 0..2 {
            let (keys, values) = reservation.layer_candidate_mut(layer).unwrap();
            for (index, slot) in keys.iter_mut().enumerate() {
                *slot = (layer * 100 + index) as f32;
            }
            for (index, slot) in values.iter_mut().enumerate() {
                *slot = (layer * 1000 + index) as f32;
            }
        }
        reservation.commit();

        assert_eq!(cache.key(0, 1).unwrap(), &[4.0, 5.0, 6.0, 7.0]);
        assert_eq!(
            cache.key(1, 0).unwrap(),
            &[100.0, 101.0, 102.0, 103.0]
        );
        assert_eq!(
            cache.value(1, 1).unwrap(),
            &[1004.0, 1005.0, 1006.0, 1007.0]
        );
    }

    #[test]
    fn validates_dimensions_and_allocation_arithmetic() {
        assert!(matches!(
            KvCache::new(0, 1, 1, 1),
            Err(Error::InvalidConfig(_))
        ));
        assert!(matches!(
            KvCache::new(usize::MAX, 2, 1, 1),
            Err(Error::InvalidConfig(_))
        ));
        assert!(matches!(
            KvCache::new(1, usize::MAX, usize::MAX, 2),
            Err(Error::InvalidConfig(_))
        ));
    }

    #[test]
    fn checks_read_and_write_bounds_before_writing() {
        let mut cache = cache();
        assert!(cache.layer_keys(2).is_err());
        assert!(cache.key(0, 0).is_err());

        let mut reservation = cache.reserve(1).unwrap();
        assert!(reservation
            .write_position(2, 0, &[1.0; 4], &[2.0; 4])
            .is_err());
        assert!(reservation
            .write_position(0, 1, &[1.0; 4], &[2.0; 4])
            .is_err());
        assert!(reservation
            .write_position(0, 0, &[1.0; 3], &[2.0; 4])
            .is_err());
        assert_eq!(reservation.key(0, 0).unwrap(), &[0.0; 4]);
        reservation
            .write_position(0, 0, &[1.0; 4], &[2.0; 4])
            .unwrap();
        reservation.commit();
        assert!(cache.key(0, 1).is_err());
    }

    #[test]
    fn reservation_is_hidden_until_commit_and_drop_aborts() {
        let mut cache = cache();
        {
            let mut reservation = cache.reserve(1).unwrap();
            assert_eq!(reservation.start_position(), 0);
            assert_eq!(reservation.end_position(), 1);
            reservation
                .write_position(0, 0, &[1.0; 4], &[2.0; 4])
                .unwrap();
            assert_eq!(reservation.key(0, 0).unwrap(), &[1.0; 4]);
        }
        assert_eq!(cache.len(), 0);
        assert!(cache.key(0, 0).is_err());

        let mut reservation = cache.reserve(1).unwrap();
        reservation
            .write_position(0, 0, &[3.0; 4], &[4.0; 4])
            .unwrap();
        reservation.commit();
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.key(0, 0).unwrap(), &[3.0; 4]);
    }

    #[test]
    fn abort_preserves_committed_prefix_and_retry_overwrites_suffix() {
        let mut cache = cache();
        let mut first = cache.reserve(1).unwrap();
        first
            .write_position(
                0,
                0,
                &[1.0, 2.0, 3.0, 4.0],
                &[5.0, 6.0, 7.0, 8.0],
            )
            .unwrap();
        first.commit();
        let prefix_keys = cache.layer_keys(0).unwrap().to_vec();
        let prefix_values = cache.layer_values(0).unwrap().to_vec();

        {
            let mut failed = cache.reserve(2).unwrap();
            failed
                .write_position(0, 1, &[9.0; 4], &[10.0; 4])
                .unwrap();
            failed
                .write_position(0, 2, &[11.0; 4], &[12.0; 4])
                .unwrap();
        }
        assert_eq!(cache.layer_keys(0).unwrap(), prefix_keys);
        assert_eq!(cache.layer_values(0).unwrap(), prefix_values);

        let mut retry = cache.reserve(1).unwrap();
        retry
            .write_position(0, 1, &[13.0; 4], &[14.0; 4])
            .unwrap();
        retry.commit();
        assert_eq!(cache.key(0, 0).unwrap(), prefix_keys);
        assert_eq!(cache.key(0, 1).unwrap(), &[13.0; 4]);
    }

    #[test]
    fn exact_capacity_is_usable_but_cannot_be_exceeded() {
        let mut cache = cache();
        cache.reserve(3).unwrap().commit();
        assert_eq!(cache.len(), 3);
        assert_eq!(cache.remaining_capacity(), 0);
        assert!(matches!(
            cache.reserve(1),
            Err(Error::CapacityExceeded {
                requested: 4,
                available: 3
            })
        ));
    }

    #[test]
    fn reservation_length_overflow_is_rejected() {
        let mut cache = cache();
        cache.reserve(1).unwrap().commit();
        assert!(matches!(
            cache.reserve(usize::MAX),
            Err(Error::CapacityExceeded {
                requested: usize::MAX,
                available: 3
            })
        ));
    }

    #[test]
    fn reset_and_truncate_only_change_visibility() {
        let mut cache = cache();
        let mut reservation = cache.reserve(3).unwrap();
        reservation
            .write_position(0, 0, &[1.0; 4], &[2.0; 4])
            .unwrap();
        reservation.commit();

        cache.truncate(1).unwrap();
        assert_eq!(cache.len(), 1);
        assert!(cache.truncate(2).is_err());
        assert_eq!(cache.key(0, 0).unwrap(), &[1.0; 4]);
        cache.reset();
        assert!(cache.is_empty());
        assert_eq!(cache.capacity(), 3);
    }

    #[test]
    fn candidate_prefix_includes_committed_and_new_positions() {
        let mut cache = cache();
        let mut initial = cache.reserve(1).unwrap();
        initial
            .write_position(0, 0, &[1.0; 4], &[2.0; 4])
            .unwrap();
        initial.commit();

        let mut next = cache.reserve(2).unwrap();
        next.write_position(0, 1, &[3.0; 4], &[4.0; 4]).unwrap();
        next.write_position(0, 2, &[5.0; 4], &[6.0; 4]).unwrap();
        assert_eq!(next.layer_keys(0).unwrap().len(), 12);
        assert_eq!(next.key(0, 0).unwrap(), &[1.0; 4]);
        assert_eq!(next.key(0, 2).unwrap(), &[5.0; 4]);
    }
}
