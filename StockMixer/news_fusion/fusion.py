"""Optional price-compatible wrapper; neither imports FinBERT nor alters StockMixer."""
import math
import torch
from torch import nn

CHANNELS=("company","industry","market")
MARKET_INTERACTIONS=("none","backbone_state","backbone_state_demeaned")
COMPANY_INTERACTIONS=("none","backbone_state")

class NewsBranch(nn.Module):
    def __init__(self,news_dim,hidden_dim,dropout,stock_state_dim=None,gate_bias_init=-2.0,
                 cross_sectional_only=False,gate_use_base_return=True,item_dim=0):
        super().__init__()
        if isinstance(gate_bias_init,bool) or not isinstance(gate_bias_init,(int,float)) or not math.isfinite(gate_bias_init):
            raise ValueError("gate_bias_init must be a finite number.")
        if not isinstance(cross_sectional_only,bool):
            raise ValueError("cross_sectional_only must be a boolean.")
        if not isinstance(gate_use_base_return,bool):
            raise ValueError("gate_use_base_return must be a boolean.")
        if isinstance(item_dim,bool) or not isinstance(item_dim,int) or item_dim<0:
            raise ValueError("item_dim must be a non-negative integer.")
        if item_dim>0 and news_dim<8+item_dim:
            raise ValueError("news_dim must be at least 8 + item_dim when item_dim > 0.")
        if cross_sectional_only and stock_state_dim is None:
            raise ValueError("cross_sectional_only requires stock_state_dim.")
        self.news_dim=news_dim
        self.item_dim=item_dim
        self.embed_dim=max(news_dim-8-item_dim,0)
        self.gate_use_base_return=gate_use_base_return
        # LayerNorm is applied ONLY to homogeneous multi-dim embeddings, never across heterogeneous
        # [0,1] sentiment probabilities, raw session-age / count statistics, or bounded [0,1] item shares.
        self.embed_norm=nn.LayerNorm(self.embed_dim) if self.embed_dim>1 else None
        self.register_buffer("stat_scale",torch.tensor([0.5,0.2,1.0,1.0,1.0]),persistent=False)
        self.adapter=nn.Sequential(nn.Linear(news_dim,hidden_dim),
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
            parts.append(clean[:,stats_start+5:])
        return torch.cat(parts,dim=-1)

    def forward(self,features,mask,base_return,stock_state=None):
        # Sanitize inactive slots before the Adapter: multiplying NaN by zero is insufficient.
        clean=torch.where(mask,features,torch.zeros_like(features))
        h=self.adapter(self._normalize_inputs(clean))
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
        return torch.where(mask,gate*correction,torch.zeros_like(base_return))

class StockMixerWithNews(nn.Module):
    def __init__(self,stock_mixer,news_dim=40,hidden_dim=32,dropout=0.0,
                 freeze_backbone=True,enabled_channels=CHANNELS,market_interaction="none",
                 gate_bias_init=-2.0,market_demean=False,gate_use_base_return=True,
                 company_interaction="none",item_dim=0):
        super().__init__()
        if not set(enabled_channels)<=set(CHANNELS):
            raise ValueError("Unknown news channel.")
        if news_dim<1 or hidden_dim<1 or not 0<=dropout<1:
            raise ValueError("Invalid adapter dimensions/dropout.")
        if isinstance(item_dim,bool) or not isinstance(item_dim,int) or item_dim<0:
            raise ValueError("item_dim must be a non-negative integer.")
        if item_dim>0 and news_dim<8+item_dim:
            raise ValueError("news_dim must be at least 8 + item_dim when item_dim > 0.")
        if market_interaction not in MARKET_INTERACTIONS:
            raise ValueError("market_interaction must be none, backbone_state, or backbone_state_demeaned.")
        if company_interaction not in COMPANY_INTERACTIONS:
            raise ValueError("company_interaction must be none or backbone_state.")
        market_uses_backbone=market_interaction in ("backbone_state","backbone_state_demeaned")
        company_uses_backbone=company_interaction=="backbone_state"
        uses_backbone=market_uses_backbone or company_uses_backbone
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
        self.enabled_channels=frozenset(enabled_channels)
        self.market_interaction=market_interaction
        self.company_interaction=company_interaction
        self._uses_backbone_state=uses_backbone
        self.gate_bias_init=float(gate_bias_init)
        self.market_demean=bool(market_demean or market_interaction=="backbone_state_demeaned")
        self.gate_use_base_return=gate_use_base_return
        state_dim=None
        if uses_backbone:
            # Per-stock temporal representation that the released StockMixer feeds into time_fc.
            state_dim=int(stock_mixer.time_fc.in_features)
            self._captured_state=None
            stock_mixer.time_fc.register_forward_pre_hook(self._capture_state)
        self.branches=nn.ModuleDict({k:NewsBranch(news_dim,hidden_dim,dropout,
            state_dim if ((k=="market" and market_uses_backbone) or (k=="company" and company_uses_backbone)) else None,
            gate_bias_init=self.gate_bias_init,
            cross_sectional_only=(self.market_demean and k=="market"),
            gate_use_base_return=self.gate_use_base_return,
            item_dim=self.item_dim) for k in CHANNELS})
        self.freeze_backbone=freeze_backbone
        if freeze_backbone:
            self.stock_mixer.requires_grad_(False)
            self.stock_mixer.eval()

    def _capture_state(self,module,inputs):
        self._captured_state=inputs[0].detach()

    def train(self,mode=True):
        super().train(mode)
        if self.freeze_backbone:
            self.stock_mixer.eval()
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
        deltas={}
        supplied={"company":(company_news,company_mask),"industry":(industry_news,industry_mask),
                  "market":(market_news,market_mask)}
        for channel in CHANNELS:
            if channel not in self.enabled_channels:
                deltas[channel]=torch.zeros_like(base)
                continue
            features,mask=self._prepare(*supplied[channel],base,channel)
            use_state=((channel=="market" and self.market_interaction in ("backbone_state","backbone_state_demeaned"))
                       or (channel=="company" and self.company_interaction=="backbone_state"))
            deltas[channel]=self.branches[channel](features,mask,base_return,
                stock_state if use_state else None)
        total=sum(deltas.values())
        # Algebraically equivalent to P_t*(1+r_base+delta), without an unnecessary roundtrip.
        prediction=base+base_price*total
        if not torch.isfinite(prediction).all():
            raise ValueError("Nonfinite fusion output.")
        if return_details:
            return prediction,{"baseline_price":base,"baseline_return":base_return,"deltas":deltas}
        return prediction
