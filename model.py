"""SR-111 and controls, extracted from the executed PCSA implementation."""
import math
import torch
from torch import nn
from torch.nn import functional as F

D_MODEL = WIDTH = 64
D_STATE = HEAD_DIM = 16
STATE = 4
EXPAND = 2
CUTOFFS = (40, 60, 80, 100)


def _require(value,message):
    if not bool(value):raise ValueError(message)


def sinusoid(length,width):
    pos=torch.arange(length,dtype=torch.float32)[:,None]
    freq=torch.exp(torch.arange(0,width,2,dtype=torch.float32)*(-math.log(10000.)/width))
    out=torch.zeros(length,width)
    out[:,0::2]=torch.sin(pos*freq);out[:,1::2]=torch.cos(pos*freq)
    return out


def dense_ssd(x,dt,A,B,C,D):
    """Exact finite causal expansion of h_t=e^(dt*A)h_(t-1)+dt*x_t*B_t.

    x:[B,L,H,P], dt:[B,L,H], A/D:[H], B/C:[B,L,N]. Accumulation
    is FP32 under AMP and FP64 for numerical reference tests. No inverses,
    positive exponentials above the diagonal, clipping or future inputs.
    """
    with torch.autocast(device_type=x.device.type,enabled=False):
        dtype=torch.float64 if x.dtype==torch.float64 else torch.float32
        x,dt,A,B,C,D=(v.to(dtype) for v in (x,dt,A,B,C,D))
        cumulative=(dt*A).permute(0,2,1).cumsum(-1)
        log_decay=cumulative[:,:,:,None]-cumulative[:,:,None,:]
        causal=torch.ones(x.shape[1],x.shape[1],device=x.device,dtype=torch.bool).tril()
        decay=torch.exp(log_decay.masked_fill(~causal,-torch.inf))
        bc=C@B.transpose(1,2)
        weights=decay*bc[:,None]
        y=(weights@(x*dt[...,None]).permute(0,2,1,3)).permute(0,2,1,3)
        return y+x*D[None,None,:,None]


def serial_ssd_reference(x,dt,A,B,C,D):
    state=x.new_zeros(x.shape[0],x.shape[2],x.shape[3],B.shape[-1]);out=[]
    for t in range(x.shape[1]):
        state=state*torch.exp(dt[:,t]*A)[...,None,None]+dt[:,t,:,None,None]*x[:,t,:,:,None]*B[:,t,None,None,:]
        out.append((state*C[:,t,None,None,:]).sum(-1)+x[:,t]*D[None,:,None])
    return torch.stack(out,1)


class GatedRMSNorm(nn.Module):
    def __init__(self,width,eps=1e-5):
        super().__init__();self.weight=nn.Parameter(torch.ones(width));self.eps=eps
    def forward(self,x,z):
        dtype=x.dtype;acc=torch.float64 if dtype==torch.float64 else torch.float32
        value=x.to(acc)*F.silu(z.to(acc))
        value=value*torch.rsqrt(value.square().mean(-1,keepdim=True)+self.eps)
        return (value*self.weight.to(acc)).to(dtype)


class DenseMamba2(nn.Module):
    """Official-compatible parameter names, restricted Mamba2/SSD equations.

    No partial-SSM MLP, tensor parallelism, incremental cache, seq_idx reset or
    fused kernel is implied. This block processes only observed prefix tokens.
    """
    def __init__(self,d_model=D_MODEL,d_state=D_STATE,d_conv=4,expand=EXPAND,headdim=HEAD_DIM):
        super().__init__()
        self.d_model=d_model;self.d_state=d_state;self.d_conv=d_conv
        self.d_inner=expand*d_model;self.headdim=headdim
        _require(self.d_inner%headdim==0,'INNER_DIMENSION_MUST_DIVIDE_HEAD_DIMENSION')
        self.nheads=self.d_inner//headdim
        self.in_proj=nn.Linear(d_model,2*self.d_inner+2*d_state+self.nheads,bias=False)
        channels=self.d_inner+2*d_state
        self.conv1d=nn.Conv1d(channels,channels,d_conv,padding=d_conv-1,groups=channels,bias=True)
        dt=torch.exp(torch.rand(self.nheads)*(math.log(.1)-math.log(.001))+math.log(.001)).clamp_min(1e-4)
        self.dt_bias=nn.Parameter(dt+torch.log(-torch.expm1(-dt)))
        self.A_log=nn.Parameter(torch.empty(self.nheads,dtype=torch.float32).uniform_(1,16).log())
        self.D=nn.Parameter(torch.ones(self.nheads))
        self.norm=GatedRMSNorm(self.d_inner,eps=1e-5)
        self.out_proj=nn.Linear(self.d_inner,d_model,bias=False)
    def forward(self,u):
        _require(u.ndim==3 and u.shape[-1]==self.d_model,'MAMBA_B_L_D_REQUIRED')
        z,xbc,dt=torch.split(self.in_proj(u),[self.d_inner,self.d_inner+2*self.d_state,self.nheads],-1)
        xbc=F.silu(self.conv1d(xbc.transpose(1,2))[:,:,:u.shape[1]].transpose(1,2))
        x,B,C=torch.split(xbc,[self.d_inner,self.d_state,self.d_state],-1)
        acc=torch.float64 if x.dtype==torch.float64 else torch.float32
        delta=F.softplus(dt.to(acc)+self.dt_bias.to(acc))
        A=-self.A_log.to(acc).exp()
        y=dense_ssd(x.reshape(*x.shape[:2],self.nheads,self.headdim),delta,A,B,C,self.D)
        y=y.reshape(*x.shape[:2],self.d_inner).to(x.dtype)
        return self.out_proj(self.norm(y,z))


class MaskedMamba2(DenseMamba2):
    """Same restricted one-group SSD equations with identity invalid updates."""
    def forward(self, u, valid):
        if valid.shape != u.shape[:2] or valid.dtype != torch.bool:
            raise ValueError("BOOLEAN_MAMBA_TOKEN_MASK_REQUIRED")
        u = torch.where(valid[..., None], u, 0.)
        z, xbc, dt = torch.split(self.in_proj(u),
                                 [self.d_inner, self.d_inner + 2*self.d_state, self.nheads], -1)
        xbc = F.silu(self.conv1d(xbc.transpose(1, 2))[:, :, :u.shape[1]].transpose(1, 2))
        xbc = torch.where(valid[..., None], xbc, 0.)
        x, b, c = torch.split(xbc, [self.d_inner, self.d_state, self.d_state], -1)
        dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        delta = torch.where(valid[..., None], F.softplus(dt.to(dtype) + self.dt_bias.to(dtype)), 0.)
        y = dense_ssd(x.reshape(*x.shape[:2], self.nheads, self.headdim), delta,
                      -self.A_log.to(dtype).exp(), b, c, self.D)
        y = y.reshape(*x.shape[:2], self.d_inner).to(x.dtype)
        result = self.out_proj(self.norm(y, z))
        return torch.where(valid[..., None], result, 0.)


class StandardBlock(nn.Module):
    def __init__(self, local=False):
        super().__init__()
        self.norm = nn.LayerNorm(WIDTH)
        # Local H4/P16/N4 matches the EPO state geometry. Across-cycle SSD
        # keeps the previously defined standard d64/expand2/state16 graph.
        self.mixer = MaskedMamba2(d_model=WIDTH, d_state=STATE if local else 16,
                                  expand=1 if local else 2, headdim=HEAD_DIM)
        self.dropout = nn.Dropout(.1)

    def forward(self, value, valid, descriptors=None):
        value = torch.where(valid[..., None], value, 0.)
        result = value + self.dropout(self.mixer(self.norm(value), valid))
        return torch.where(valid[..., None], result, 0.)


class Frontend(nn.Module):
    def __init__(self, raw_patch=False):
        super().__init__()
        self.raw_patch = bool(raw_patch)
        self.embedding = nn.Sequential(nn.Linear(40 if raw_patch else 16, WIDTH), nn.GELU(), nn.LayerNorm(WIDTH))
        self.phase_embedding = nn.Parameter(torch.empty(2, WIDTH).normal_(std=.02))
        # Only the raw-index B0 uses storage-patch positions. A path position
        # must not depend on the number of original stored samples or padding.
        if raw_patch:
            self.register_buffer("patch_position", sinusoid(15, WIDTH))

    def forward(self, raw, point_mask, features, path_mask):
        batch = len(raw)
        if self.raw_patch:
            clean = torch.where(point_mask[..., None], raw, 0.)
            signals = clean.reshape(batch, 100, 2, 15, 10, 3).transpose(-1, -2).flatten(-2)
            masks = point_mask.reshape(batch, 100, 2, 15, 10)
            valid = masks.any(-1)
            tokens = self.embedding(torch.cat((signals, masks.to(signals.dtype)), -1))
            tokens = tokens + self.patch_position[None, None, None]
        else:
            if features is None or path_mask is None:
                raise ValueError("PRECOMPUTED_SUPPORTED_PATH_REQUIRED")
            if features.shape[:3] != (batch, 100, 2) or features.shape[-1] != 16 or path_mask.shape != features.shape[:-1]:
                raise ValueError("PATH_B_100_2_T_16_REQUIRED")
            if path_mask.dtype != torch.bool or not bool(torch.isfinite(features[path_mask]).all()):
                raise ValueError("FINITE_SUPPORTED_PATH_AND_BOOLEAN_MASK_REQUIRED")
            if not bool((path_mask.any(-1) == point_mask.any(-1)).all()):
                raise ValueError("PATH_AND_RAW_OBSERVED_PHASE_SUPPORT_MUST_MATCH")
            valid = path_mask
            tokens = self.embedding(torch.where(valid[..., None], features, 0.))
        tokens = tokens + self.phase_embedding[None, None, :, None]
        return torch.where(valid[..., None], tokens, 0.), valid


def prefix_support(raw, point_mask, cutoff):
    """Validate only permitted observations and mask before any learned layer."""
    if cutoff not in CUTOFFS:
        raise ValueError('REGISTERED_CUTOFF_40_60_80_100_REQUIRED')
    if raw.ndim != 5 or tuple(raw.shape[1:]) != (100, 2, 150, 3):
        raise ValueError('NORMALIZED_RAW_B_100_2_150_3_REQUIRED')
    if point_mask.shape != raw.shape[:-1] or point_mask.dtype != torch.bool:
        raise ValueError('BOOLEAN_OBSERVED_POINT_MASK_REQUIRED')
    allowed = torch.arange(100, device=raw.device)[None, :, None, None] < cutoff
    support = point_mask & allowed
    if not bool(torch.isfinite(raw[support]).all()):
        raise ValueError('FINITE_OBSERVED_PREFIX_VIQ_REQUIRED')
    return support


def flow(state, delta, theta):
    rate, mean = theta
    decay = torch.exp(-rate * delta)
    return decay * state + (-torch.expm1(-rate * delta)) * mean


def rate_bias(r):
    rate = torch.logspace(math.log10(.3), math.log10(30.), r) - 1e-4
    return torch.log(torch.expm1(rate))


class Generator(nn.Module):
    def __init__(self, r):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 2*r))
        with torch.no_grad():
            self.net[-1].weight[:r].zero_()
            self.net[-1].bias[:r].copy_(rate_bias(r))
            self.net[-1].weight[r:].normal_(std=1e-3)
            self.net[-1].bias[r:].zero_()

    def forward(self, c):
        rate, mean = self.net(c).chunk(2, -1)
        return F.softplus(rate) + 1e-4, mean.tanh()


def selection_kernel(delta, A, B, C):
    """K[t,j,h], including the write delta, in FP64 for descriptive analysis."""
    d, a, b, cv = (v.double() for v in (delta, A, B, C))
    cumulative = (d * a).permute(0, 2, 1).cumsum(-1)
    decay_log = cumulative[..., :, None] - cumulative[..., None, :]
    causal = torch.ones(d.shape[1], d.shape[1], device=d.device, dtype=torch.bool).tril()
    decay = decay_log.masked_fill(~causal, -torch.inf).exp()
    return decay * (cv @ b.transpose(-1, -2))[:, None] * d.permute(0, 2, 1)[:, :, None]


class SelfReferenceFlow(nn.Module):
    """Construct a fresh network. No private initializer or trained weights are loaded."""
    def __init__(self, arm="SR-111"):
        super().__init__()
        routes = {f"SR-{i:03b}" for i in range(8)}
        if arm not in routes | {"PM16", "NORM", "FUSE"}:
            raise ValueError(arm)
        self.sr_arm = arm
        self.capture_selection = False
        self.capture_records = (1, 20, 100)
        self.frontend = Frontend(raw_patch=True)
        self.local = StandardBlock(local=True)
        self.cycle_projection = nn.Linear(132, 64)
        self.condition_blocks = nn.ModuleList([StandardBlock(), StandardBlock()])
        self.condition_norm = nn.LayerNorm(64)
        self.condition_pool = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 16))
        self.generator_f = Generator(16)
        self.state_projection = nn.Sequential(nn.Linear(128, 40), nn.GELU(), nn.Linear(40, 16))
        self.anchor_head = nn.Sequential(nn.Linear(32, 32), nn.GELU(), nn.Linear(32, 1))
        self.decoder = nn.Sequential(nn.Linear(16, 64), nn.GELU(), nn.Linear(64, 1, bias=False))
        nn.init.normal_(self.decoder[-1].weight, std=.01)
        self.register_buffer("record_position", sinusoid(100, 64))
        self.register_buffer("query_records", torch.linspace(101., 5000., 128, dtype=torch.float64).round().long())
        if arm == "FUSE":
            self.fusion = nn.Linear(128, 64)
            nn.init.zeros_(self.fusion.weight)
            nn.init.zeros_(self.fusion.bias)


    def local_block(self, raw_tokens, reference_tokens, valid):
        if self.sr_arm in ('PM16', 'SR-000', 'NORM'):
            if not self.capture_selection:
                return self.local(raw_tokens, valid)
            bits = (False, False, False)
        elif self.sr_arm == 'FUSE':
            raw_tokens = raw_tokens + self.fusion(torch.cat((raw_tokens, reference_tokens), -1))
            if not self.capture_selection:
                return self.local(raw_tokens, valid)
            bits = (False, False, False)
        else:
            bits = tuple(x == '1' for x in self.sr_arm[-3:])
        value = torch.where(valid[..., None], raw_tokens, 0.)
        mixer = self.local.mixer
        raw_norm = torch.where(valid[..., None], self.local.norm(value), 0.)
        projected = mixer.in_proj(raw_norm)
        z, xbc, dt = torch.split(projected, [64, 72, 4], -1)
        x, B, C = torch.split(xbc, [64, 4, 4], -1)
        if any(bits):
            reference_tokens = torch.where(valid[..., None], reference_tokens, 0.)
            ref_norm = torch.where(valid[..., None], self.local.norm(reference_tokens), 0.)
            ref_projected = mixer.in_proj(ref_norm)
            _, ref_xbc, ref_dt = torch.split(ref_projected, [64, 72, 4], -1)
            _, ref_B, ref_C = torch.split(ref_xbc, [64, 4, 4], -1)
            dt = ref_dt if bits[0] else dt
            B = ref_B if bits[1] else B
            C = ref_C if bits[2] else C
        combined = torch.cat((x, B, C), -1)
        combined = F.silu(mixer.conv1d(combined.transpose(1, 2))[:, :, :value.shape[1]].transpose(1, 2))
        combined = torch.where(valid[..., None], combined, 0.)
        x, B, C = torch.split(combined, [64, 4, 4], -1)
        dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        delta = torch.where(valid[..., None], F.softplus(dt.to(dtype) + mixer.dt_bias.to(dtype)), 0.)
        A = -mixer.A_log.to(dtype).exp()
        y = dense_ssd(x.reshape(*x.shape[:2], 4, 16), delta, A, B, C, mixer.D)
        result = mixer.out_proj(mixer.norm(y.reshape(*x.shape[:2], 64).to(x.dtype), z))
        output = torch.where(valid[..., None], value + self.local.dropout(result), 0.)
        if self.capture_selection:
            take = self._capture_indices
            self.selection_details = dict(
                delta=delta[take].detach(), B=B[take].detach(), C=C[take].detach(),
                content=x[take].detach(), gate=z[take].detach(),
                valid=valid[take].detach(), A=A.detach(),
                kernel=selection_kernel(delta[take], A, B[take], C[take]).detach())
        return output

    def local_encode_views(self, raw, reference, point_mask, cutoff):
        mask = prefix_support(raw, point_mask, cutoff)
        prefix_support(reference, point_mask, cutoff)
        raw = torch.where(mask[..., None], raw, 0.)
        reference = torch.where(mask[..., None], reference, 0.)
        if self.sr_arm == 'NORM':
            raw = reference
        tokens, valid = self.frontend(raw, mask, None, None)
        need_ref = self.sr_arm == 'FUSE' or (self.sr_arm.startswith('SR-') and self.sr_arm != 'SR-000')
        reference_tokens = self.frontend(reference, mask, None, None)[0] if need_ref else tokens
        if self.capture_selection:
            positions = torch.tensor([r - 1 for r in self.capture_records], device=raw.device)
            b = torch.arange(len(raw), device=raw.device)[:, None, None]
            p = torch.arange(2, device=raw.device)[None, None, :]
            self._capture_indices = ((b * 100 + positions[None, :, None]) * 2 + p).flatten()
        shape = tokens.shape
        tokens = self.local_block(tokens.reshape(-1, 15, 64), reference_tokens.reshape(-1, 15, 64), valid.reshape(-1, 15)).reshape(shape)
        pooled = (tokens * valid[..., None]).sum(-2) / valid.sum(-1).clamp_min(1)[..., None]
        phase_valid = mask.any(-1)
        edges = mask[..., 1:] & mask[..., :-1]
        lengths = torch.where(edges, (raw[..., 1:, :] - raw[..., :-1, :]).abs().sum(-1), 0.).sum(-1)
        e = self.cycle_projection(torch.cat((pooled.flatten(2), phase_valid.to(raw.dtype), lengths), -1))
        v = phase_valid.any(-1)
        e = torch.where(v[..., None], e, 0.)
        return e[:, :cutoff], v[:, :cutoff]

    def infer(self, raw, point_mask, cutoff=100, history_identity=False, theta_override=None, reference=None):
        if cutoff not in (40, 60, 80, 100):
            raise ValueError('REGISTERED_PREFIX_REQUIRED')
        if reference is None:
            if self.sr_arm not in ('PM16', 'SR-000'):
                raise ValueError('AUTHENTICATED_REFERENCE_VIEW_REQUIRED')
            reference = raw
        e, valid = self.local_encode_views(raw, reference, point_mask, cutoff)
        value = torch.where(valid[..., None], e + self.record_position[None, :cutoff], 0.)
        for block in self.condition_blocks:
            value = block(value, valid)
        value = torch.where(valid[..., None], self.condition_norm(value), 0.)
        mean = value.sum(1) / valid.sum(1).clamp_min(1)[:, None]
        indices = torch.where(valid, torch.arange(cutoff, device=value.device)[None], -1).max(-1).values
        last = value[torch.arange(len(value), device=value.device), indices.clamp_min(0)]
        last = torch.where((indices >= 0)[:, None], last, 0.)
        summary = torch.cat((mean, last), -1)
        condition = self.condition_pool(summary)
        theta = self.generator_f(condition)
        if theta_override is not None:
            _, theta = theta_override
        state = self.state_projection(summary).tanh()
        anchor = self.anchor_head(torch.cat((state, condition), -1)).squeeze(-1)
        return state, anchor, theta, dict(c=condition, theta_f=theta, valid=valid)

    def forward(self, raw, point_mask, reference=None, query_records=None, cutoff=100, return_context=False):
        state, anchor, theta, context = self.infer(raw, point_mask, cutoff, reference=reference)
        q = self.query_records if query_records is None else torch.as_tensor(query_records, device=raw.device)
        if q.ndim != 1 or not bool(torch.isfinite(q).all() and (q >= cutoff).all()):
            raise ValueError('KNOWN_FUTURE_QUERY_REQUIRED')
        tau = (q.to(raw.dtype) - cutoff) / 1000.
        future = flow(state[:, None], tau[None, :, None], (theta[0][:, None], theta[1][:, None]))
        correction = self.decoder(future).squeeze(-1) - self.decoder(state).squeeze(-1)[:, None]
        correction = torch.where((q == cutoff)[None], 0., correction)
        result = dict(queries=anchor[:, None] + correction, anchor=anchor)
        if return_context:
            result['context'] = dict(context, state=state, future=future)
        return result

    def forward_physical(self, physical_viq, point_mask, original_scaler, reference_scaler, **kwargs):
        from views import construct_views
        import numpy as np
        physical = np.asarray(physical_viq, dtype=np.float32)
        mask = np.asarray(point_mask, dtype=bool)
        if physical.ndim == 4:
            physical, mask = physical[None], mask[None]
        cutoff = kwargs.get('cutoff', 100)
        allowed = np.arange(100)[None, :, None, None] < cutoff
        mask = mask & (allowed if mask.ndim == 4 else allowed[0])
        physical = np.where(mask[..., None], physical, np.float32(0))
        R, N, _ = construct_views(physical, mask, original_scaler, reference_scaler)
        device = next(self.parameters()).device
        return self(torch.as_tensor(R, device=device), torch.as_tensor(mask, device=device),
                    reference=torch.as_tensor(N, device=device), **kwargs)


