"""Optional price-compatible wrapper; neither imports FinBERT nor alters StockMixer."""
import math
import torch
from torch import nn

CHANNELS=("company","industry","market")
MARKET_INTERACTIONS=("none","backbone_state","backbone_state_demeaned","film_orth")
COMPANY_INTERACTIONS=("none","backbone_state","backbone_state_orth","backbone_state_cap")
INDUSTRY_INTERACTIONS=("none","backbone_state","backbone_state_orth","backbone_state_cap","linear_demeaned")
PEAD_CONTEXT_DIM=4
GROUPED_ITEM_DIM=5
# Indices into ITEM_CODES = ("2.02","5.02","1.01","7.01","8.01","2.03","2.01","5.07","5.03","9.01") + ("other",)
_ITEM_GROUP_INDICES=(
    (0,),            # grp_earnings: 2.02
    (2,5,6,10),      # grp_major_corp: 1.01, 2.03, 2.01, other
    (3,4),           # grp_disclosure: 7.01, 8.01
    (1,7,8),         # grp_governance: 5.02, 5.07, 5.03
    (9,),            # grp_exhibit: 9.01
)


def _compute_pead_context(stock_x):
    """Universal, zero-leakage price/volatility context from stock_x[:, :, -1] (close, t-15..t)."""
    close=stock_x[:,:,-1].detach().clamp_min(1e-6)
    rets=((close[:,1:]-close[:,:-1])/close[:,:-1]).clamp(-0.3,0.3)
    ret_1d=rets[:,-1]
    ret_5d=((close[:,-1]-close[:,-6])/close[:,-6]).clamp(-0.5,0.5)
    ret_1d_ex=ret_1d-ret_1d.median()
    ret_5d_ex=ret_5d-ret_5d.median()
    vol_15d=rets.std(dim=1,unbiased=False)
    z_1d=(ret_1d_ex/(vol_15d+0.005)).clamp(-3.0,3.0)
    return torch.stack([
        (ret_1d_ex*10.0).clamp(-3.0,3.0),
        (ret_5d_ex*5.0).clamp(-3.0,3.0),
        z_1d,
        (vol_15d*20.0).clamp(0.0,3.0),
    ],dim=-1)


class NewsBranch(nn.Module):
    def __init__(self,news_dim,hidden_dim,dropout,stock_state_dim=None,gate_bias_init=-2.0,
                 cross_sectional_only=False,gate_use_base_return=True,item_dim=0,
                 orthogonalize_base_return=False,max_shrink_slope=None,
                 group_item_features=False,context_dim=0,demean_active=False):
        super().__init__()
        if isinstance(gate_bias_init,bool) or not isinstance(gate_bias_init,(int,float)) or not math.isfinite(gate_bias_init):
            raise ValueError("gate_bias_init must be a finite number.")
        if not isinstance(cross_sectional_only,bool):
            raise ValueError("cross_sectional_only must be a boolean.")
        if not isinstance(gate_use_base_return,bool):
            raise ValueError("gate_use_base_return must be a boolean.")
        if not isinstance(orthogonalize_base_return,bool):
            raise ValueError("orthogonalize_base_return must be a boolean.")
        if not isinstance(group_item_features,bool):
            raise ValueError("group_item_features must be a boolean.")
        if not isinstance(demean_active,bool):
            raise ValueError("demean_active must be a boolean.")
        if isinstance(context_dim,bool) or not isinstance(context_dim,int) or context_dim<0:
            raise ValueError("context_dim must be a non-negative integer.")
        if max_shrink_slope is not None and (isinstance(max_shrink_slope,bool) or not isinstance(max_shrink_slope,(int,float)) or not math.isfinite(max_shrink_slope) or max_shrink_slope<0):
            raise ValueError("max_shrink_slope must be None or a non-negative finite number.")
        if isinstance(item_dim,bool) or not isinstance(item_dim,int) or item_dim<0:
            raise ValueError("item_dim must be a non-negative integer.")
        if item_dim>0 and news_dim<8+item_dim:
            raise ValueError("news_dim must be at least 8 + item_dim when item_dim > 0.")
        if group_item_features and item_dim!=11:
            raise ValueError("group_item_features requires item_dim=11.")
        if cross_sectional_only and stock_state_dim is None:
            raise ValueError("cross_sectional_only requires stock_state_dim.")
        if (orthogonalize_base_return or max_shrink_slope is not None) and stock_state_dim is None:
            raise ValueError("orthogonalize_base_return/max_shrink_slope requires stock_state_dim.")
        self.news_dim=news_dim
        self.item_dim=item_dim
        self.group_item_features=group_item_features
        self.effective_item_dim=GROUPED_ITEM_DIM if group_item_features else item_dim
        self.context_dim=context_dim
        self.embed_dim=max(news_dim-8-item_dim,0)
        self.adapter_in_dim=(news_dim-item_dim+self.effective_item_dim)+context_dim
        self.gate_use_base_return=gate_use_base_return
        self.orthogonalize_base_return=orthogonalize_base_return
        self.demean_active=demean_active
        self.max_shrink_slope=float(max_shrink_slope) if max_shrink_slope is not None else None
        # LayerNorm is applied ONLY to homogeneous multi-dim embeddings, never across heterogeneous
        # [0,1] sentiment probabilities, raw session-age / count statistics, or bounded [0,1] item shares.
        self.embed_norm=nn.LayerNorm(self.embed_dim) if self.embed_dim>1 else None
        self.register_buffer("stat_scale",torch.tensor([0.5,0.2,1.0,1.0,1.0]),persistent=False)
        self.adapter=nn.Sequential(nn.Linear(self.adapter_in_dim,hidden_dim),
            nn.GELU(),nn.Dropout(dropout))
        self.gate=nn.Linear(hidden_dim+(1 if gate_use_base_return else 0),1)
        self.head=nn.Linear(hidden_dim,1)
        nn.init.constant_(self.gate.bias,float(gate_bias_init))
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.stock_state_dim=stock_state_dim
        self.cross_sectional_only=cross_sectional_only
        if cross_sectional_only:
            # Keep self.head in state_dict for schema compatibility, but exclude it from optimization.
            self.head.requires_grad_(False)
        if stock_state_dim is not None:
            # A shared news vector h is projected onto each stock's own frozen backbone state s_i:
            # delta_i = gate_i * (head(h) + w^T (h * P s_i)). Without this term a broadcast channel is
            # a monotone function of base_return and cannot change the cross-sectional ranking.
            self.stock_norm=nn.LayerNorm(stock_state_dim)
            self.stock_proj=nn.Linear(stock_state_dim,hidden_dim)
            self.interaction=nn.Linear(hidden_dim,1,bias=False)
            nn.init.zeros_(self.interaction.weight)

    def _normalize_inputs(self,clean):
        if self.news_dim<8:
            return clean
        probs=clean[:,:3]
        stats_start=3+self.embed_dim
        stats=clean[:,stats_start:stats_start+5]*self.stat_scale.to(dtype=clean.dtype)
        parts=[probs]
        if self.embed_dim>0:
            embed=clean[:,3:stats_start]
            if self.embed_norm is not None:
                embed=self.embed_norm(embed)
            parts.append(embed)
        parts.append(stats)
        if self.item_dim>0:
            items=clean[:,stats_start+5:]
            if self.group_item_features:
                grouped=[items[:,idx].sum(dim=-1,keepdim=True).clamp(0.0,1.0) for idx in _ITEM_GROUP_INDICES]
                items=torch.cat(grouped,dim=-1)
            parts.append(items)
        return torch.cat(parts,dim=-1)

    def forward(self,features,mask,base_return,stock_state=None,context=None):
        # Sanitize inactive slots before the Adapter: multiplying NaN by zero is insufficient.
        clean=torch.where(mask,features,torch.zeros_like(features))
        normed=self._normalize_inputs(clean)
        if self.context_dim>0:
            if context is None or context.shape!=(base_return.shape[0],self.context_dim):
                raise ValueError("Branch context requires shape [N,context_dim].")
            clean_ctx=torch.where(mask,context.to(dtype=normed.dtype),torch.zeros_like(context,dtype=normed.dtype))
            normed=torch.cat([normed,clean_ctx],dim=-1)
        h=self.adapter(normed)
        gate_input=torch.cat([h,base_return],dim=-1) if self.gate_use_base_return else h
        gate=torch.sigmoid(self.gate(gate_input))
        if self.cross_sectional_only:
            if stock_state is None or stock_state.shape!=(base_return.shape[0],self.stock_state_dim):
                raise ValueError("Stock-conditioned branch requires backbone states of shape [N,state_dim].")
            # Remove the broadcast head(h) shortcut and demean across active stocks so the market
            # branch can only learn cross-sectional relative strength, not a market-wide level shift.
            correction=self.interaction(h*self.stock_proj(self.stock_norm(stock_state)))
            raw=gate*correction
            active=mask[:,0]
            if int(active.sum().item())>1:
                raw=raw-raw[active].mean()
            return torch.where(mask,raw,torch.zeros_like(base_return))
        correction=self.head(h)
        if self.stock_state_dim is not None:
            if stock_state is None or stock_state.shape!=(base_return.shape[0],self.stock_state_dim):
                raise ValueError("Stock-conditioned branch requires backbone states of shape [N,state_dim].")
            correction=correction+self.interaction(h*self.stock_proj(self.stock_norm(stock_state)))
        raw=gate*correction
        if self.orthogonalize_base_return or self.max_shrink_slope is not None:
            active=mask[:,0]
            if int(active.sum().item())>1:
                b_act=base_return[active,0].detach()
                b_c=b_act-b_act.mean()
                denom=(b_c*b_c).sum()
                if float(denom.item())>1e-12:
                    d_act=raw[active,0]
                    d_c=d_act-d_act.mean()
                    beta=(d_c*b_c).sum()/denom
                    remove=beta if self.orthogonalize_base_return else torch.clamp(beta+self.max_shrink_slope,max=0.0)
                    proj=torch.zeros_like(raw)
                    proj[active,0]=remove*b_c
                    raw=raw-proj
        if self.demean_active:
            active=mask[:,0]
            if int(active.sum().item())>1:
                shift=torch.zeros_like(raw)
                shift[active,0]=raw[active,0].mean()
                raw=raw-shift
        return torch.where(mask,raw,torch.zeros_like(base_return))

class MarketFiLMBranch(nn.Module):
    """Minimal-prior Stage-3 macro FiLM modulator over frozen stock_state and frozen C/I deltas.
    Enforces bitwise zero-init, zero-shrinkage orthogonality vs frozen Stage-2 return, and zero mean."""
    def __init__(self,news_dim,hidden_dim,dropout,stock_state_dim,gate_bias_init=0.0,item_dim=0):
        super().__init__()
        if stock_state_dim is None or stock_state_dim<1:
            raise ValueError("MarketFiLMBranch requires stock_state_dim.")
        if isinstance(gate_bias_init,bool) or not isinstance(gate_bias_init,(int,float)) or not math.isfinite(gate_bias_init):
            raise ValueError("gate_bias_init must be a finite number.")
        self.news_dim=news_dim
        self.item_dim=item_dim
        self.embed_dim=max(news_dim-8-item_dim,0)
        self.stock_state_dim=stock_state_dim
        self.cross_sectional_only=True
        self.orthogonalize_base_return=True
        self.embed_norm=nn.LayerNorm(self.embed_dim) if self.embed_dim>1 else None
        self.register_buffer("stat_scale",torch.tensor([0.5,0.2,1.0,1.0,1.0]),persistent=False)
        self.adapter=nn.Sequential(nn.Linear(news_dim,hidden_dim),nn.GELU(),nn.Dropout(dropout))
        # Macro-only gate (never reads base_return, blocking nonlinear shrinkage shortcuts).
        self.gate=nn.Linear(hidden_dim,1)
        nn.init.constant_(self.gate.bias,float(gate_bias_init))
        self.stock_norm=nn.LayerNorm(stock_state_dim)
        self.stock_proj=nn.Linear(stock_state_dim,hidden_dim)
        self.film_gamma=nn.Linear(hidden_dim,hidden_dim)
        self.film_beta=nn.Linear(hidden_dim,hidden_dim)
        self.interaction=nn.Linear(hidden_dim,1,bias=False)
        nn.init.zeros_(self.interaction.weight)
        self.channel_gain=nn.Linear(hidden_dim,2)
        nn.init.zeros_(self.channel_gain.weight)
        nn.init.zeros_(self.channel_gain.bias)

    def _normalize_inputs(self,clean):
        if self.news_dim<8:
            return clean
        probs=clean[:,:3]
        stats_start=3+self.embed_dim
        stats=clean[:,stats_start:stats_start+5]*self.stat_scale.to(dtype=clean.dtype)
        parts=[probs]
        if self.embed_dim>0:
            embed=clean[:,3:stats_start]
            if self.embed_norm is not None:
                embed=self.embed_norm(embed)
            parts.append(embed)
        parts.append(stats)
        if self.item_dim>0:
            parts.append(clean[:,stats_start+5:])
        return torch.cat(parts,dim=-1)

    def forward(self,features,mask,base_return,stock_state=None,context=None,channel_deltas=None,ref_return=None):
        if stock_state is None or stock_state.shape!=(base_return.shape[0],self.stock_state_dim):
            raise ValueError("MarketFiLMBranch requires backbone states of shape [N,state_dim].")
        clean=torch.where(mask,features,torch.zeros_like(features))
        normed=self._normalize_inputs(clean)
        h=self.adapter(normed)
        gate=torch.sigmoid(self.gate(h))
        u=self.stock_proj(self.stock_norm(stock_state))
        gamma=torch.tanh(self.film_gamma(h))
        beta=self.film_beta(h)
        r_film=torch.nn.functional.gelu((1.0+gamma)*u+beta)-torch.nn.functional.gelu(u)
        delta_state=self.interaction(r_film)
        if channel_deltas is not None:
            c_delta,i_delta=channel_deltas
            gains=0.5*torch.tanh(self.channel_gain(h))
            delta_ci=gains[:,0:1]*c_delta+gains[:,1:2]*i_delta
            raw=gate*(delta_state+delta_ci)
        else:
            raw=gate*delta_state
        active=mask[:,0]
        if int(active.sum().item())>1:
            ref=(ref_return if ref_return is not None else base_return)[active,0].detach()
            ref_c=ref-ref.mean()
            denom=(ref_c*ref_c).sum()
            if float(denom.item())>1e-12:
                d_act=raw[active,0]
                d_c=d_act-d_act.mean()
                beta_slope=(d_c*ref_c).sum()/denom
                proj=torch.zeros_like(raw)
                proj[active,0]=beta_slope*ref_c
                raw=raw-proj
            shift=torch.zeros_like(raw)
            shift[active,0]=raw[active,0].mean()
            raw=raw-shift
        return torch.where(mask,raw,torch.zeros_like(base_return))


class LinearDemeanedBranch(nn.Module):
    """Ultra-parsimonious price-blind demeaned linear branch (zero stock_state, zero base_return).

    Zero-initialized weights guarantee exact E0/Stage-1 identity at initialization and zero-news=zero-delta.
    Zero-padded trailing feature slots receive exact zero gradients forever.
    """
    def __init__(self,news_dim):
        super().__init__()
        if isinstance(news_dim,bool) or not isinstance(news_dim,int) or news_dim<1:
            raise ValueError("LinearDemeanedBranch requires a positive integer news_dim.")
        self.news_dim=news_dim
        self.stock_state_dim=None
        self.gate_use_base_return=False
        self.demean_active=True
        self.head=nn.Linear(news_dim,1,bias=False)
        nn.init.zeros_(self.head.weight)

    def forward(self,features,mask,base_return,stock_state=None,context=None):
        clean=torch.where(mask,features,torch.zeros_like(features))
        mf=mask.to(dtype=clean.dtype)
        raw=self.head(clean)*mf
        cnt=mf.sum()
        mean=raw.sum()/cnt.clamp_min(1.0)
        do_dm=(cnt>1.5).to(dtype=clean.dtype)
        return torch.where(mask,raw-do_dm*mean,torch.zeros_like(base_return))


class StockMixerWithNews(nn.Module):
    def __init__(self,stock_mixer,news_dim=40,hidden_dim=32,dropout=0.0,
                 freeze_backbone=True,enabled_channels=CHANNELS,market_interaction="none",
                 gate_bias_init=-2.0,market_demean=False,gate_use_base_return=True,
                 company_interaction="none",item_dim=0,group_item_features=False,
                 use_pead_context=False,industry_interaction="none",freeze_channels=(),
                 industry_demean=False,industry_gate_use_base_return=None):
        super().__init__()
        if not set(enabled_channels)<=set(CHANNELS):
            raise ValueError("Unknown news channel.")
        if not set(freeze_channels)<=set(CHANNELS):
            raise ValueError("Unknown frozen news channel.")
        if news_dim<1 or hidden_dim<1 or not 0<=dropout<1:
            raise ValueError("Invalid adapter dimensions/dropout.")
        if isinstance(item_dim,bool) or not isinstance(item_dim,int) or item_dim<0:
            raise ValueError("item_dim must be a non-negative integer.")
        if item_dim>0 and news_dim<8+item_dim:
            raise ValueError("news_dim must be at least 8 + item_dim when item_dim > 0.")
        if not isinstance(group_item_features,bool):
            raise ValueError("group_item_features must be a boolean.")
        if group_item_features and item_dim!=11:
            raise ValueError("group_item_features requires item_dim=11.")
        if not isinstance(use_pead_context,bool):
            raise ValueError("use_pead_context must be a boolean.")
        if not isinstance(industry_demean,bool):
            raise ValueError("industry_demean must be a boolean.")
        if industry_gate_use_base_return is not None and not isinstance(industry_gate_use_base_return,bool):
            raise ValueError("industry_gate_use_base_return must be None or a boolean.")
        if market_interaction not in MARKET_INTERACTIONS:
            raise ValueError("market_interaction must be none, backbone_state, backbone_state_demeaned, or film_orth.")
        if company_interaction not in COMPANY_INTERACTIONS:
            raise ValueError("company_interaction must be none, backbone_state, backbone_state_orth, or backbone_state_cap.")
        if industry_interaction not in INDUSTRY_INTERACTIONS:
            raise ValueError("industry_interaction must be none, backbone_state, backbone_state_orth, backbone_state_cap, or linear_demeaned.")
        market_uses_backbone=market_interaction in ("backbone_state","backbone_state_demeaned","film_orth")
        company_uses_backbone=company_interaction in ("backbone_state","backbone_state_orth","backbone_state_cap")
        industry_uses_backbone=industry_interaction in ("backbone_state","backbone_state_orth","backbone_state_cap")
        uses_backbone=market_uses_backbone or company_uses_backbone or industry_uses_backbone
        if uses_backbone and not freeze_backbone:
            raise ValueError("backbone_state conditioning requires a frozen backbone.")
        if isinstance(gate_bias_init,bool) or not isinstance(gate_bias_init,(int,float)) or not math.isfinite(gate_bias_init):
            raise ValueError("gate_bias_init must be a finite number.")
        if not isinstance(market_demean,bool):
            raise ValueError("market_demean must be a boolean.")
        if not isinstance(gate_use_base_return,bool):
            raise ValueError("gate_use_base_return must be a boolean.")
        if market_demean and not market_uses_backbone:
            raise ValueError("market_demean requires backbone_state market_interaction.")
        self.stock_mixer=stock_mixer
        self.news_dim=news_dim
        self.item_dim=item_dim
        self.group_item_features=group_item_features
        self.use_pead_context=use_pead_context
        self.enabled_channels=frozenset(enabled_channels)
        self.freeze_channels=frozenset(freeze_channels)
        self.market_interaction=market_interaction
        self.company_interaction=company_interaction
        self.industry_interaction=industry_interaction
        self._uses_backbone_state=uses_backbone
        self.gate_bias_init=float(gate_bias_init)
        self.market_demean=bool(market_demean or market_interaction in ("backbone_state_demeaned","film_orth"))
        self.industry_demean=bool(industry_demean or industry_interaction=="linear_demeaned")
        self.gate_use_base_return=gate_use_base_return
        self.industry_gate_use_base_return=gate_use_base_return if industry_gate_use_base_return is None else bool(industry_gate_use_base_return)
        state_dim=None
        if uses_backbone:
            # Per-stock temporal representation that the released StockMixer feeds into time_fc.
            state_dim=int(stock_mixer.time_fc.in_features)
            self._captured_state=None
            stock_mixer.time_fc.register_forward_pre_hook(self._capture_state)
        self.branches=nn.ModuleDict({k:(MarketFiLMBranch(news_dim,hidden_dim,dropout,state_dim,
            gate_bias_init=self.gate_bias_init,item_dim=self.item_dim)
            if (k=="market" and market_interaction=="film_orth") else LinearDemeanedBranch(news_dim)
            if (k=="industry" and industry_interaction=="linear_demeaned") else NewsBranch(news_dim,hidden_dim,dropout,
            state_dim if ((k=="market" and market_uses_backbone) or (k=="company" and company_uses_backbone) or (k=="industry" and industry_uses_backbone)) else None,
            gate_bias_init=self.gate_bias_init,
            cross_sectional_only=(self.market_demean and k=="market"),
            gate_use_base_return=(self.industry_gate_use_base_return if k=="industry" else self.gate_use_base_return),
            item_dim=self.item_dim,
            orthogonalize_base_return=((company_interaction=="backbone_state_orth" and k=="company") or (industry_interaction=="backbone_state_orth" and k=="industry")),
            max_shrink_slope=(0.15 if ((company_interaction=="backbone_state_cap" and k=="company") or (industry_interaction=="backbone_state_cap" and k=="industry")) else None),
            group_item_features=(self.group_item_features and k=="company"),
            context_dim=(PEAD_CONTEXT_DIM if (self.use_pead_context and k=="company") else 0),
            demean_active=(self.industry_demean and k=="industry"))) for k in CHANNELS})
        self.freeze_backbone=freeze_backbone
        if freeze_backbone:
            self.stock_mixer.requires_grad_(False)
            self.stock_mixer.eval()
        for ch in self.freeze_channels:
            self.branches[ch].requires_grad_(False)
            self.branches[ch].eval()

    def _capture_state(self,module,inputs):
        self._captured_state=inputs[0].detach()

    def train(self,mode=True):
        super().train(mode)
        if self.freeze_backbone:
            self.stock_mixer.eval()
        for ch in self.freeze_channels:
            self.branches[ch].eval()
        return self

    def _prepare(self,features,mask,baseline,channel):
        n=baseline.shape[0]
        if mask is None:
            if features is not None:
                raise ValueError(channel+"_mask is required when features are supplied.")
            return torch.zeros(n,self.news_dim,device=baseline.device,dtype=baseline.dtype),torch.zeros_like(baseline,dtype=torch.bool)
        if not torch.is_tensor(mask) or mask.device!=baseline.device:
            raise ValueError(channel+" mask must be a tensor on the model device.")
        if mask.ndim==0:
            mask=mask.reshape(1,1)
        elif mask.ndim==1:
            mask=mask[:,None]
        mask_shapes=((n,1),(1,1)) if channel=="market" else ((n,1),)
        if mask.shape not in mask_shapes or not torch.isfinite(mask).all() or not ((mask==0)|(mask==1)).all():
            raise ValueError(channel+" mask must be binary [N,1] or [1,1].")
        mask=mask.bool().expand(n,1)
        if features is None:
            if mask.any():
                raise ValueError(channel+" features are missing for an active mask.")
            features=baseline.new_zeros(n,self.news_dim)
        if not torch.is_tensor(features) or features.device!=baseline.device:
            raise ValueError(channel+" features must be a tensor on the model device.")
        if features.ndim==1 and channel=="market":
            features=features[None]
        feature_shapes=((n,self.news_dim),(1,self.news_dim)) if channel=="market" else ((n,self.news_dim),)
        if features.shape not in feature_shapes:
            raise ValueError(channel+" features must have shape [N,news_dim] (market may broadcast).")
        features=features.to(dtype=baseline.dtype).expand(n,self.news_dim)
        if not torch.isfinite(features[mask[:,0]]).all():
            raise ValueError(channel+" active features must be finite.")
        return features,mask

    def forward(self,stock_x,base_price,company_news=None,industry_news=None,market_news=None,
                company_mask=None,industry_mask=None,market_mask=None,return_details=False):
        if base_price.shape!=(stock_x.shape[0],1) or base_price.device!=stock_x.device:
            raise ValueError("base_price must have shape [N,1] on the stock input device.")
        if not torch.isfinite(base_price).all() or (base_price<=0).any():
            raise ValueError("base_price must be finite and strictly positive.")
        stock_state=None
        if self._uses_backbone_state:
            self._captured_state=None
            base=self.stock_mixer(stock_x)
            stock_state,self._captured_state=self._captured_state,None
            if stock_state is None or not torch.isfinite(stock_state).all():
                raise ValueError("Backbone state capture failed or is nonfinite.")
        else:
            base=self.stock_mixer(stock_x)
        if base.shape!=base_price.shape or not torch.isfinite(base).all():
            raise ValueError("Backbone must return finite prices of shape [N,1].")
        base_return=(base-base_price)/base_price
        pead_ctx=_compute_pead_context(stock_x) if self.use_pead_context else None
        deltas={}
        supplied={"company":(company_news,company_mask),"industry":(industry_news,industry_mask),
                  "market":(market_news,market_mask)}
        for channel in CHANNELS:
            if channel not in self.enabled_channels:
                deltas[channel]=torch.zeros_like(base)
                continue
            features,mask=self._prepare(*supplied[channel],base,channel)
            if channel=="market" and self.market_interaction=="film_orth":
                c_det=deltas["company"].detach()
                i_det=deltas["industry"].detach()
                ref_ret=(base_return+c_det+i_det).detach()
                deltas[channel]=self.branches[channel](features,mask,base_return,
                    stock_state,channel_deltas=(c_det,i_det),ref_return=ref_ret)
                continue
            use_state=((channel=="market" and self.market_interaction in ("backbone_state","backbone_state_demeaned"))
                       or (channel=="company" and self.company_interaction in ("backbone_state","backbone_state_orth","backbone_state_cap"))
                       or (channel=="industry" and self.industry_interaction in ("backbone_state","backbone_state_orth","backbone_state_cap")))
            deltas[channel]=self.branches[channel](features,mask,base_return,
                stock_state if use_state else None,
                context=(pead_ctx if (channel=="company" and self.use_pead_context) else None))
        total=sum(deltas.values())
        # Algebraically equivalent to P_t*(1+r_base+delta), without an unnecessary roundtrip.
        prediction=base+base_price*total
        if not torch.isfinite(prediction).all():
            raise ValueError("Nonfinite fusion output.")
        if return_details:
            return prediction,{"baseline_price":base,"baseline_return":base_return,"deltas":deltas}
        return prediction
