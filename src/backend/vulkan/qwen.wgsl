@group(0) @binding(0) var<storage,read_write> a:array<f32>;
@group(0) @binding(1) var<storage,read_write> b:array<f32>;
@group(0) @binding(2) var<storage,read_write> c:array<f32>;
@group(0) @binding(3) var<storage,read_write> d:array<f32>;
@group(0) @binding(4) var<storage,read_write> e:array<u32>;
// Weight buffers are padded to 16 bytes and read as vec4 words: one load
// fetches four f32 or eight BF16 weights.
@group(0) @binding(5) var<storage,read> f:array<vec4<u32>>;
@group(0) @binding(6) var<storage,read> p:array<u32>;
@group(0) @binding(7) var<storage,read_write> status:array<atomic<u32>>;

fn finite(v:f32)->bool{return v==v && abs(v)<=3.402823466e38;}
fn check(v:f32){if(!finite(v)){atomicOr(&status[0],1u);}}
fn word(index:u32)->u32{return f[index/4u][index%4u];}
// Matrix and embedding buffers use one representation for the whole model.
fn weight(index:u32)->f32{
    if(WEIGHT_FORMAT==0u){return bitcast<f32>(word(index));}
    if(WEIGHT_FORMAT==1u){
        let packed=word(index/2u);
        let bits=(packed >> ((index%2u)*16u)) & 0xffffu;
        return bitcast<f32>(bits << 16u);
    }
    let block=index/32u;
    let within=index%32u;
    let words=select(5u,9u,WEIGHT_FORMAT==2u);
    let base=block*words;
    let scale=bitcast<f32>(word(base));
    if(WEIGHT_FORMAT==2u){
        let packed=word(base+1u+within/4u);
        let unsigned=(packed >> ((within%4u)*8u)) & 255u;
        let decoded=select(i32(unsigned),i32(unsigned)-256,unsigned>=128u);
        return f32(decoded)*scale;
    }
    let packed=word(base+1u+within/8u);
    let code=(packed >> ((within%8u)*4u)) & 15u;
    return f32(i32(code)-8)*scale;
}

// Element k of a BF16 pair word is the low half for even k, the high half for odd k.
fn bf16_lo4(q:vec4<u32>)->vec4<f32>{
    return vec4<f32>(bitcast<f32>(q.x<<16u),bitcast<f32>(q.x&0xffff0000u),bitcast<f32>(q.y<<16u),bitcast<f32>(q.y&0xffff0000u));
}
fn bf16_hi4(q:vec4<u32>)->vec4<f32>{
    return vec4<f32>(bitcast<f32>(q.z<<16u),bitcast<f32>(q.z&0xffff0000u),bitcast<f32>(q.w<<16u),bitcast<f32>(q.w&0xffff0000u));
}
fn act4(x:u32)->vec4<f32>{return vec4<f32>(b[x],b[x+1u],b[x+2u],b[x+3u]);}
// Elements per vec4 word in the vectorized paths; 0 selects the scalar path.
fn vector_width(cols:u32)->u32{
    if(WEIGHT_FORMAT==1u && cols%8u==0u){return 8u;}
    if(WEIGHT_FORMAT==0u && cols%4u==0u){return 4u;}
    return 0u;
}
// Weights in vec4 word v of a row, as one or two vec4<f32>.
fn row_word_dot(q:vec4<u32>,x:u32)->f32{
    if(WEIGHT_FORMAT==1u){return dot(bf16_lo4(q),act4(x))+dot(bf16_hi4(q),act4(x+4u));}
    return dot(bitcast<vec4<f32>>(q),act4(x));
}
// One lane's partial dot product of weight row `row` with b, over 64 lanes.
fn row_dot(row:u32,cols:u32,lane:u32)->f32{
    let width=vector_width(cols);
    var sum0=0.0;
    var sum1=0.0;
    if(width>0u){
        let n=cols/width;
        let start=row*n;
        for(var v=lane;v<n;v+=128u){
            sum0+=row_word_dot(f[start+v],v*width);
            let v2=v+64u;
            if(v2<n){sum1+=row_word_dot(f[start+v2],v2*width);}
        }
        return sum0+sum1;
    }
    let base=row*cols;
    for(var i=lane;i<cols;i+=64u){sum0+=weight(base+i)*b[i];}
    return sum0;
}

// p: local token row, width
@compute @workgroup_size(64) fn embed(@builtin(global_invocation_id) id:vec3<u32>){let i=id.x;if(i<p[1]){let v=weight(p[0]*p[1]+i);check(v);b[i]=v;}}

var<workgroup> reduction:array<f32,64>;
var<workgroup> winning_id:array<u32,64>;


// p: rows, width, epsilon bits
@compute @workgroup_size(64) fn norm(@builtin(workgroup_id) group:vec3<u32>,@builtin(local_invocation_index) lane:u32){
    let row=group.x;if(row>=p[0]){return;}let width=p[1];let base=row*width;
    var ss=0.0;for(var i=lane;i<width;i+=64u){let v=a[base+i];ss+=v*v;}
    reduction[lane]=ss;workgroupBarrier();
    for(var stride=32u;stride>0u;stride>>=1u){if(lane<stride){reduction[lane]+=reduction[lane+stride];}workgroupBarrier();}
    if(lane==0u){check(reduction[0]);}let scale=inverseSqrt(reduction[0]/f32(width)+bitcast<f32>(p[2]));check(scale);
    for(var i=lane;i<width;i+=64u){let v=a[base+i]*scale*b[i];check(v);c[base+i]=v;}
}
@compute @workgroup_size(64) fn norm_in_place(@builtin(workgroup_id) group:vec3<u32>,@builtin(local_invocation_index) lane:u32){
    let row=group.x;if(row>=p[0]){return;}let width=p[1];let base=row*width;
    var ss=0.0;for(var i=lane;i<width;i+=64u){let v=a[base+i];ss+=v*v;}
    reduction[lane]=ss;workgroupBarrier();
    for(var stride=32u;stride>0u;stride>>=1u){if(lane<stride){reduction[lane]+=reduction[lane+stride];}workgroupBarrier();}
    if(lane==0u){check(reduction[0]);}let scale=inverseSqrt(reduction[0]/f32(width)+bitcast<f32>(p[2]));check(scale);
    for(var i=lane;i<width;i+=64u){let v=a[base+i]*scale*b[i];check(v);a[base+i]=v;}
}

// p: head_dim, starting position, theta bits, batch. Compute each factor only
// once per tile, then reuse it for Q/K across every head and decoder layer.
@compute @workgroup_size(64) fn rope_prepare(@builtin(global_invocation_id) id:vec3<u32>){
    let half=p[0]/2u;let i=id.x;let token=id.y;if(i>=half || token>=p[3]){return;}
    let angle=f32(p[1]+token)/pow(bitcast<f32>(p[2]),f32(i*2u)/f32(p[0]));
    let co=cos(angle);let si=sin(angle);check(co);check(si);
    b[token*p[0]+i]=co;b[token*p[0]+half+i]=si;
}

// p: heads, head_dim. b contains the prepared split-half factors.
@compute @workgroup_size(64) fn rope(@builtin(global_invocation_id) id:vec3<u32>){let half=p[1]/2u;let pair=id.x;if(pair>=p[0]*half){return;}let h=pair/half;let i=pair%half;let co=b[i];let si=b[half+i];let base=h*p[1];let x=a[base+i];let y=a[base+i+half];a[base+i]=x*co-y*si;a[base+i+half]=y*co+x*si;check(a[base+i]);check(a[base+i+half]);}

// p: layer, layers, capacity, kv_width, position
@compute @workgroup_size(64) fn kv_write(@builtin(global_invocation_id) id:vec3<u32>){let i=id.x;if(i>=p[3]){return;}let plane=p[2]*p[3];let layer_base=p[0]*2u*plane;let pos=p[4]*p[3]+i;c[layer_base+pos]=a[i];c[layer_base+plane+pos]=b[i];}

// p: layer, capacity, position, q_heads, kv_heads, head_dim.
// One workgroup reduces a QK score; the scratch index is head * capacity + position.
@compute @workgroup_size(64) fn attention_scores(@builtin(workgroup_id) group:vec3<u32>,@builtin(local_invocation_index) lane:u32){
    let pos=group.x;
    let qh=group.y;
    if(pos>p[2] || qh>=p[3]){return;}
    let dim=p[5];
    let kvh=qh/(p[3]/p[4]);
    let kvwidth=p[4]*dim;
    let layer_base=p[0]*2u*p[1]*kvwidth;
    var score=0.0;
    for(var j=lane;j<dim;j+=64u){score+=a[qh*dim+j]*b[layer_base+pos*kvwidth+kvh*dim+j];}
    reduction[lane]=score;
    workgroupBarrier();
    for(var stride=32u;stride>0u;stride>>=1u){
        if(lane<stride){reduction[lane]+=reduction[lane+stride];}
        workgroupBarrier();
    }
    if(lane==0u){
        check(reduction[0]);
        let scaled=reduction[0]*inverseSqrt(f32(dim));
        check(scaled);
        d[qh*p[1]+pos]=scaled;
    }
}

// Normalize scores once per head. d contains scratch scores and is overwritten with probabilities.
@compute @workgroup_size(64) fn attention_softmax(@builtin(workgroup_id) group:vec3<u32>,@builtin(local_invocation_index) lane:u32){
    let qh=group.x;if(qh>=p[3]){return;}
    var maximum=-3.402823466e38;
    for(var pos=lane;pos<=p[2];pos+=64u){maximum=max(maximum,d[qh*p[1]+pos]);}
    reduction[lane]=maximum;workgroupBarrier();
    for(var stride=32u;stride>0u;stride>>=1u){if(lane<stride){reduction[lane]=max(reduction[lane],reduction[lane+stride]);}workgroupBarrier();}
    maximum=reduction[0];check(maximum);workgroupBarrier();
    var denom=0.0;
    for(var pos=lane;pos<=p[2];pos+=64u){denom+=exp(d[qh*p[1]+pos]-maximum);}
    reduction[lane]=denom;workgroupBarrier();
    for(var stride=32u;stride>0u;stride>>=1u){if(lane<stride){reduction[lane]+=reduction[lane+stride];}workgroupBarrier();}
    denom=reduction[0];check(denom);
    for(var pos=lane;pos<=p[2];pos+=64u){let probability=exp(d[qh*p[1]+pos]-maximum)/denom;check(probability);d[qh*p[1]+pos]=probability;}
}

// Each lane owns one output dimension and reuses the stored probabilities.
@compute @workgroup_size(64) fn attention(@builtin(global_invocation_id) id:vec3<u32>){
    let out=id.x;
    let qwidth=p[3]*p[5];
    if(out>=qwidth){return;}
    let qh=out/p[5];
    let dim=out%p[5];
    let kvh=qh/(p[3]/p[4]);
    let kvwidth=p[4]*p[5];
    let plane=p[1]*kvwidth;
    let layer_base=p[0]*2u*plane;
    var value=0.0;
    for(var pos=0u;pos<=p[2];pos++){
        value+=d[qh*p[1]+pos]*b[layer_base+plane+pos*kvwidth+kvh*p[5]+dim];
    }
    check(value);
    c[out]=value;
}

// p[0] = vocabulary size. Each workgroup emits a score and token ID.
@compute @workgroup_size(64) fn argmax_stripes(@builtin(workgroup_id) group:vec3<u32>,@builtin(local_invocation_index) lane:u32){
    let i=group.x*64u+lane;
    var value=-3.402823466e38;
    if(i<p[0]){value=a[i];check(value);}
    reduction[lane]=value;winning_id[lane]=i;workgroupBarrier();
    for(var stride=32u;stride>0u;stride>>=1u){
        if(lane<stride){
            let other=reduction[lane+stride];let other_id=winning_id[lane+stride];
            if(other>reduction[lane] || (other==reduction[lane] && other_id<winning_id[lane])){
                reduction[lane]=other;winning_id[lane]=other_id;
            }
        }
        workgroupBarrier();
    }
    if(lane==0u){b[group.x]=reduction[0];e[group.x]=winning_id[0];}
}
// p[0] = stripe count. A single workgroup reduces the stripe outputs.
// c carries raw token-ID bits; no floating-point operation is applied to them.
@compute @workgroup_size(64) fn argmax_finish(@builtin(local_invocation_index) lane:u32){
    var best=-3.402823466e38;var index=0xffffffffu;
    for(var i=lane;i<p[0];i+=64u){
        let value=a[i];let candidate=e[i];
        if(value>best || (value==best && candidate<index)){best=value;index=candidate;}
    }
    reduction[lane]=best;winning_id[lane]=index;workgroupBarrier();
    for(var stride=32u;stride>0u;stride>>=1u){
        if(lane<stride){
            let other=reduction[lane+stride];let other_id=winning_id[lane+stride];
            if(other>reduction[lane] || (other==reduction[lane] && other_id<winning_id[lane])){
                reduction[lane]=other;winning_id[lane]=other_id;
            }
        }
        workgroupBarrier();
    }
    if(lane==0u){c[0]=bitcast<f32>(winning_id[0]);}
}

// p: length. a += b
@compute @workgroup_size(64) fn residual(@builtin(global_invocation_id) id:vec3<u32>){let i=id.x;if(i<p[0]){let v=a[i]+b[i];check(v);a[i]=v;}}

// p: length. a = silu(a)*b
@compute @workgroup_size(64) fn swiglu(@builtin(global_invocation_id) id:vec3<u32>){let i=id.x;if(i<p[0]){let x=a[i];var s=0.0;if(x>=0.0){s=x/(1.0+exp(-x));}else{let ex=exp(x);s=x*ex/(1.0+ex);}let v=s*b[i];check(v);a[i]=v;}}

// Four independent 64-lane rows reduce vocabulary workgroup scheduling overhead.
// p: rows, cols, global row offset, dispatch X width (in four-row groups).
var<workgroup> head_reduction:array<f32,256>;
@compute @workgroup_size(256) fn head(@builtin(workgroup_id) group:vec3<u32>,@builtin(local_invocation_index) local:u32){
    let lane=local%64u;
    let row=(group.y*p[3]+group.x)*4u+local/64u;
    let base=local-lane;
    var sum=0.0;
    // Inactive tail rows must still reach every workgroup barrier.
    if(row<p[0]){sum=row_dot(row,p[1],lane);}
    head_reduction[local]=sum;
    workgroupBarrier();
    for(var stride=32u;stride>0u;stride>>=1u){
        if(lane<stride){head_reduction[local]+=head_reduction[local+stride];}
        workgroupBarrier();
    }
    if(lane==0u && row<p[0]){check(head_reduction[base]);c[p[2]+row]=head_reduction[base];}
}

// Batched kernels use at most eight tokens. p: local embedding row, width, slot.
@compute @workgroup_size(64) fn batch_embed(@builtin(global_invocation_id) id:vec3<u32>){
    let i=id.x;if(i<p[1]){let v=weight(p[0]*p[1]+i);check(v);b[p[2]*p[1]+i]=v;}
}

// p: rows, cols, batch size, output stride, output offset, dispatch X width (in four-row
// groups). Four independent 64-lane rows per workgroup, like `head`; each lane loads a
// weight word once and uses it for every token position in the tile.
@compute @workgroup_size(256) fn batch_gemm(@builtin(workgroup_id) group:vec3<u32>,@builtin(local_invocation_index) local:u32){
    let lane=local%64u;
    let row=(group.y*p[5]+group.x)*4u+local/64u;
    let base=local-lane;
    let live=row<p[0];
    var sums:array<f32,8>;
    let cols=p[1];
    let width=vector_width(cols);
    if(live && width>0u){
        let n=cols/width;
        let start=row*n;
        for(var v=lane;v<n;v+=64u){
            let q=f[start+v];
            for(var token=0u;token<p[2];token++){sums[token]+=row_word_dot(q,token*cols+v*width);}
        }
    } else if(live){
        for(var i=lane;i<cols;i+=64u){
            let w=weight(row*cols+i);
            for(var token=0u;token<p[2];token++){sums[token]+=w*b[token*cols+i];}
        }
    }
    // Inactive tail rows must still reach every workgroup barrier.
    for(var token=0u;token<p[2];token++){
        head_reduction[local]=sums[token];workgroupBarrier();
        for(var stride=32u;stride>0u;stride>>=1u){if(lane<stride){head_reduction[local]+=head_reduction[local+stride];}workgroupBarrier();}
        if(lane==0u && live){check(head_reduction[base]);c[token*p[3]+p[4]+row]=head_reduction[base];}
        workgroupBarrier();
    }
}

// p: heads, head_dim, starting position, theta bits, batch.
@compute @workgroup_size(64) fn batch_rope(@builtin(global_invocation_id) id:vec3<u32>){
    let half=p[1]/2u;let pair=id.x;let token=id.y;
    if(pair>=p[0]*half || token>=p[4]){return;}
    let h=pair/half;let i=pair%half;
    let co=b[token*p[1]+i];let si=b[token*p[1]+half+i];let base=token*p[0]*p[1]+h*p[1];
    let x=a[base+i];let y=a[base+i+half];
    a[base+i]=x*co-y*si;a[base+i+half]=y*co+x*si;
    check(a[base+i]);check(a[base+i+half]);
}

// p: layer, capacity, kv_width, starting position, batch.
@compute @workgroup_size(64) fn batch_kv_write(@builtin(global_invocation_id) id:vec3<u32>){
    let i=id.x;let token=id.y;if(i>=p[2] || token>=p[4]){return;}
    let plane=p[1]*p[2];let layer_base=p[0]*2u*plane;
    let pos=(p[3]+token)*p[2]+i;
    c[layer_base+pos]=a[token*p[2]+i];
    c[layer_base+plane+pos]=b[token*p[2]+i];
}

// p: layer, capacity, starting position, q_heads, kv_heads, head_dim.
// group.z is the query token; group.x is a cached key position.
@compute @workgroup_size(64) fn batch_attention_scores(@builtin(workgroup_id) group:vec3<u32>,@builtin(local_invocation_index) lane:u32){
    let pos=group.x;let qh=group.y;let token=group.z;
    if(pos>p[2]+token || qh>=p[3]){return;}
    let dim=p[5];let kvh=qh/(p[3]/p[4]);let kvwidth=p[4]*dim;
    let layer_base=p[0]*2u*p[1]*kvwidth;
    var score=0.0;
    for(var j=lane;j<dim;j+=64u){score+=a[token*p[3]*dim+qh*dim+j]*b[layer_base+pos*kvwidth+kvh*dim+j];}
    reduction[lane]=score;workgroupBarrier();
    for(var stride=32u;stride>0u;stride>>=1u){if(lane<stride){reduction[lane]+=reduction[lane+stride];}workgroupBarrier();}
    if(lane==0u){let scaled=reduction[0]*inverseSqrt(f32(dim));check(scaled);d[(token*p[3]+qh)*p[1]+pos]=scaled;}
}

@compute @workgroup_size(64) fn batch_attention_softmax(@builtin(workgroup_id) group:vec3<u32>,@builtin(local_invocation_index) lane:u32){
    let qh=group.x;let token=group.y;let end=p[2]+token;let base=(token*p[3]+qh)*p[1];
    var maximum=-3.402823466e38;
    for(var pos=lane;pos<=end;pos+=64u){maximum=max(maximum,d[base+pos]);}
    reduction[lane]=maximum;workgroupBarrier();
    for(var stride=32u;stride>0u;stride>>=1u){if(lane<stride){reduction[lane]=max(reduction[lane],reduction[lane+stride]);}workgroupBarrier();}
    maximum=reduction[0];check(maximum);workgroupBarrier();
    var denom=0.0;for(var pos=lane;pos<=end;pos+=64u){denom+=exp(d[base+pos]-maximum);}
    reduction[lane]=denom;workgroupBarrier();
    for(var stride=32u;stride>0u;stride>>=1u){if(lane<stride){reduction[lane]+=reduction[lane+stride];}workgroupBarrier();}
    denom=reduction[0];check(denom);
    for(var pos=lane;pos<=end;pos+=64u){let probability=exp(d[base+pos]-maximum)/denom;check(probability);d[base+pos]=probability;}
}

@compute @workgroup_size(64) fn batch_attention(@builtin(global_invocation_id) id:vec3<u32>){
    let out=id.x;let token=id.y;let qwidth=p[3]*p[5];if(out>=qwidth){return;}
    let qh=out/p[5];let dim=out%p[5];let kvh=qh/(p[3]/p[4]);
    let kvwidth=p[4]*p[5];let plane=p[1]*kvwidth;let layer_base=p[0]*2u*plane;
    var value=0.0;
    for(var pos=0u;pos<=p[2]+token;pos++){
        value+=d[(token*p[3]+qh)*p[1]+pos]*b[layer_base+plane+pos*kvwidth+kvh*p[5]+dim];
    }
    check(value);c[token*qwidth+out]=value;
}

// p: vocabulary, stripe count, batch.
@compute @workgroup_size(64) fn batch_argmax_stripes(@builtin(workgroup_id) group:vec3<u32>,@builtin(local_invocation_index) lane:u32){
    let i=group.x*64u+lane;let token=group.y;if(token>=p[2]){return;}
    var value=-3.402823466e38;if(i<p[0]){value=a[token*p[0]+i];check(value);}
    reduction[lane]=value;winning_id[lane]=i;workgroupBarrier();
    for(var stride=32u;stride>0u;stride>>=1u){
        if(lane<stride){let other=reduction[lane+stride];let other_id=winning_id[lane+stride];
            if(other>reduction[lane] || (other==reduction[lane] && other_id<winning_id[lane])){reduction[lane]=other;winning_id[lane]=other_id;}}
        workgroupBarrier();
    }
    if(lane==0u){b[token*p[1]+group.x]=reduction[0];e[token*p[1]+group.x]=winning_id[0];}
}
@compute @workgroup_size(64) fn batch_argmax_finish(@builtin(workgroup_id) group:vec3<u32>,@builtin(local_invocation_index) lane:u32){
    let token=group.x;let base=token*p[0];var best=-3.402823466e38;var index=0xffffffffu;
    for(var i=lane;i<p[0];i+=64u){let value=a[base+i];let candidate=e[base+i];
        if(value>best || (value==best && candidate<index)){best=value;index=candidate;}}
    reduction[lane]=best;winning_id[lane]=index;workgroupBarrier();
    for(var stride=32u;stride>0u;stride>>=1u){
        if(lane<stride){let other=reduction[lane+stride];let other_id=winning_id[lane+stride];
            if(other>reduction[lane] || (other==reduction[lane] && other_id<winning_id[lane])){reduction[lane]=other;winning_id[lane]=other_id;}}
        workgroupBarrier();
    }
    if(lane==0u){c[token]=bitcast<f32>(winning_id[0]);}
}
