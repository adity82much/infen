use crate::{Error, Result};

/// A borrowed, contiguous, row-major two-dimensional `f32` tensor.
///
/// Construction validates positive dimensions and checks that `rows * cols`
/// does not overflow and describes the complete backing slice. The type stores
/// no strides because the first scalar implementation only needs contiguous
/// matrices.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MatrixRef<'a> {
    data: &'a [f32],
    rows: usize,
    cols: usize,
}

impl<'a> MatrixRef<'a> {
    /// Creates a positive-dimension matrix view over exactly `rows * cols` values.
    pub(crate) fn new(data: &'a [f32], rows: usize, cols: usize) -> Result<Self> {
        if rows == 0 || cols == 0 {
            return Err(Error::InvalidTensor(format!(
                "matrix dimensions must be nonzero, got shape [{rows}, {cols}]"
            )));
        }

        let expected_len = rows.checked_mul(cols).ok_or_else(|| {
            Error::InvalidTensor(format!(
                "matrix shape [{rows}, {cols}] overflows the addressable element count"
            ))
        })?;

        if data.len() != expected_len {
            return Err(Error::InvalidTensor(format!(
                "matrix shape [{rows}, {cols}] requires {expected_len} elements, but storage has {}",
                data.len()
            )));
        }

        Ok(Self { data, rows, cols })
    }

    /// Returns the number of rows.
    pub(crate) const fn rows(&self) -> usize {
        self.rows
    }

    /// Returns the number of columns.
    pub(crate) const fn cols(&self) -> usize {
        self.cols
    }

    /// Returns the number of elements in the matrix.
    pub(crate) const fn len(&self) -> usize {
        self.data.len()
    }

    /// Returns whether the matrix contains no elements.
    pub(crate) const fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Returns the complete contiguous storage in row-major order.
    pub(crate) const fn as_slice(&self) -> &'a [f32] {
        self.data
    }

    /// Returns a row, or an error when `index` is outside the matrix.
    pub(crate) fn row(&self, index: usize) -> Result<&'a [f32]> {
        if index >= self.rows {
            return Err(Error::InvalidTensor(format!(
                "row index {index} is out of bounds for matrix shape [{}, {}]",
                self.rows, self.cols
            )));
        }

        let start = index.checked_mul(self.cols).ok_or_else(|| {
            Error::InvalidTensor(format!(
                "row offset overflows for index {index} and matrix shape [{}, {}]",
                self.rows, self.cols
            ))
        })?;
        let end = start.checked_add(self.cols).ok_or_else(|| {
            Error::InvalidTensor(format!(
                "row end overflows for index {index} and matrix shape [{}, {}]",
                self.rows, self.cols
            ))
        })?;

        self.data.get(start..end).ok_or_else(|| {
            Error::InvalidTensor(format!(
                "row {index} falls outside storage for matrix shape [{}, {}]",
                self.rows, self.cols
            ))
        })
    }

    /// Returns a reference to one element, or `None` when either index is out of bounds.
    pub(crate) fn get(&self, row: usize, col: usize) -> Option<&'a f32> {
        if row >= self.rows || col >= self.cols {
            return None;
        }

        row.checked_mul(self.cols)
            .and_then(|offset| offset.checked_add(col))
            .and_then(|offset| self.data.get(offset))
    }
}

#[cfg(test)]
mod tests {
    use super::MatrixRef;
    use crate::Error;

    #[test]
    fn exposes_shape_storage_rows_and_elements() {
        let data = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let matrix = MatrixRef::new(&data, 2, 3).unwrap();

        assert_eq!(matrix.rows(), 2);
        assert_eq!(matrix.cols(), 3);
        assert_eq!(matrix.len(), 6);
        assert!(!matrix.is_empty());
        assert_eq!(matrix.as_slice(), &data);
        assert_eq!(matrix.row(0).unwrap(), &[1.0, 2.0, 3.0]);
        assert_eq!(matrix.row(1).unwrap(), &[4.0, 5.0, 6.0]);
        assert_eq!(matrix.get(1, 2), Some(&6.0));
    }

    #[test]
    fn rejects_shape_mismatch() {
        let error = MatrixRef::new(&[1.0, 2.0, 3.0], 2, 2).unwrap_err();

        assert!(matches!(error, Error::InvalidTensor(_)));
        assert!(error.to_string().contains("requires 4 elements"));
    }

    #[test]
    fn rejects_dimension_multiplication_overflow() {
        let error = MatrixRef::new(&[], usize::MAX, 2).unwrap_err();

        assert!(matches!(error, Error::InvalidTensor(_)));
        assert!(error.to_string().contains("overflows"));
    }

    #[test]
    fn rejects_out_of_bounds_rows() {
        let matrix = MatrixRef::new(&[1.0, 2.0], 1, 2).unwrap();
        let error = matrix.row(1).unwrap_err();

        assert!(matches!(error, Error::InvalidTensor(_)));
        assert!(error.to_string().contains("out of bounds"));
        assert_eq!(matrix.get(0, 2), None);
        assert_eq!(matrix.get(1, 0), None);
    }

    #[test]
    fn rejects_zero_dimensions() {
        for shape in [(0, 7), (7, 0), (0, 0)] {
            let error = MatrixRef::new(&[], shape.0, shape.1).unwrap_err();
            assert!(matches!(error, Error::InvalidTensor(_)));
            assert!(error.to_string().contains("must be nonzero"));
        }
    }

    #[test]
    fn row_borrow_cannot_outlive_backing_storage() {
        let data = vec![1.0, 2.0];
        let row = MatrixRef::new(&data, 1, 2).unwrap().row(0).unwrap();

        assert_eq!(row, &[1.0, 2.0]);
    }
}
