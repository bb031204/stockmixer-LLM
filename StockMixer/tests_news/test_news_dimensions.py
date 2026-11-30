import tempfile
import unittest
from pathlib import Path
import torch
import numpy as np
from news_fusion.encoder import encode_articles
from news_fusion.panel import build_panel
from news_fusion.dataset import NewsPanel
from news_fusion.fusion import StockMixerWithNews
from tests_news.test_pipeline import make_axis,article,company,FakeBackend
from tests_news.test_fusion import baseline


class NewsDimensionTests(unittest.TestCase):
    def test_configurable_projection_changes_only_news_shape_and_keeps_stats(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);axis,schedule=make_axis(root)
            encode_articles([article()],FakeBackend(),root/'features',root/'cache')
            manifest=build_panel(axis,schedule,root/'features',[company()],[],root/'panel',
                                 projection='random_projection',decision_lookback=2,components=16)
            self.assertEqual(manifest['feature_dim'],24)
            self.assertEqual(manifest['transform']['components'],16)
            panel=NewsPanel(root/'panel')
            row=panel.features['company'][0,1]
            self.assertEqual(row.shape,(24,))
            np.testing.assert_allclose(row[:3],[.6,.1,.3])
            self.assertAlmostEqual(float(row[19]),float(np.log(2)),places=5)
            self.assertEqual(panel.decision(1)['company_news'].shape,(2,24))
            del row,panel  # Release Windows memory maps before removing the fixture directory.

    def test_smaller_pca_still_fits_training_articles_only(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);axis,schedule=make_axis(root)
            rows=[article('a'),article('b'),article('future',publication='2020-03-16T18:00:00Z')]
            encode_articles(rows,FakeBackend(),root/'features',root/'cache')
            manifest=build_panel(axis,schedule,root/'features',[company('a'),company('b'),company('future')],[],
                                 root/'panel',decision_lookback=2,components=1)
            self.assertEqual(manifest['feature_dim'],9)
            self.assertEqual(manifest['transform']['eligible_training_articles'],2)
            self.assertEqual(manifest['transform']['fitted_articles'],2)
            self.assertEqual(NewsPanel(root/'panel').features['company'].shape,(2,8,9))

    def test_alternate_news_width_keeps_original_stockmixer_bitwise_at_initialization(self):
        torch.manual_seed(123);torch.set_num_threads(1)
        original=baseline.StockMixer(12,16,5,4,3)
        wrapper=StockMixerWithNews(original,news_dim=24,hidden_dim=32)
        x=torch.rand(12,16,5);price=torch.rand(12,1)+.5
        supplied={key:torch.randn(12,24) for key in ('company_news','industry_news','market_news')}
        masks={key:torch.ones(12,1) for key in ('company_mask','industry_mask','market_mask')}
        self.assertTrue(torch.equal(original(x),wrapper(x,price,**supplied,**masks)))
        self.assertEqual(wrapper.stock_mixer.state_dict().keys(),original.state_dict().keys())

    def test_disabled_embedding_builds_8dim_panel_preserves_finbert_cache_and_passes_audit(self):
        from types import SimpleNamespace
        import yaml
        from news_fusion.configuration import load_llm_config
        from news_fusion.final_acceptance import audit_panel
        from news_fusion.pipeline import validate_panel_settings
        from news_fusion.protocol import PROJECT
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);axis,schedule=make_axis(root)
            rows=[article('a'),article('b')]
            encode_articles(rows,FakeBackend(),root/'features',root/'cache')
            # 768-dim fp16 cache stays intact for event clustering even when panel embedding is disabled.
            cached_vectors=np.load(root/'features/article_embeddings_fp16.npy',allow_pickle=False)
            self.assertEqual(cached_vectors.shape,(2,768))
            del cached_vectors
            links=[dict(company('a'),source_confidence=0.85),dict(company('b'),source_confidence=0.75)]
            manifest=build_panel(axis,schedule,root/'features',links,[],root/'panel',
                                 projection='pca',decision_lookback=2,components=0)
            self.assertEqual(manifest['feature_dim'],8)
            self.assertEqual(manifest['transform']['fit_mode'],'disabled')
            self.assertEqual(manifest['transform']['components'],0)
            self.assertEqual(manifest['feature_names'],[
                'p_positive','p_negative','p_neutral',
                'log1p_article_count','mean_age_sessions','inferred_share','mean_importance','importance_available_ratio'])
            self.assertEqual(manifest['strength_basis_counts'].get('channel_source_confidence',0)>0,True)
            row=None
            panel=NewsPanel(root/'panel')
            try:
                row=np.array(panel.features['company'][0,1],copy=True)
                self.assertEqual(row.shape,(8,))
                np.testing.assert_allclose(row[:3],[.6,.1,.3])
                self.assertAlmostEqual(float(row[3]),float(np.log(3)),places=5)
                self.assertAlmostEqual(float(row[6]),0.80,places=5)
                self.assertAlmostEqual(float(row[7]),1.0,places=5)
                llm=load_llm_config(PROJECT/'configs/llm.yaml')
                self.assertFalse(llm['panel']['use_embedding'])
                self.assertEqual(llm['fusion']['news_dim'],8)
                enc=panel.manifest['article_encoder']
                llm['panel'].update(mode='retrospective',decision_lookback=2,lookback_sessions=5,
                                    decay_tau_sessions=3.0,simulated_latency_seconds=0,
                                    relation_time_basis='decision_and_event')
                llm['finbert'].update(model_id=enc.get('model_id'),max_length=enc.get('max_length'),pooling=enc.get('embedding_method'))
                llm['market_channel']=None
                llm['edgar_8k_sic']=None
                llm['edgar_8k_company']=None
                llm['fusion']['enabled_channels']=['company']
                validate_panel_settings(panel,llm,axis)
                # Toggling use_embedding=True with news_dim='auto' resolves to projection_components+8 and rejects the 8-dim panel.
                raw_cfg=yaml.safe_load((PROJECT/'configs/llm.yaml').read_text(encoding='utf-8-sig'))
                raw_cfg['panel']['use_embedding']=True
                raw_cfg['fusion']['news_dim']='auto'
                cfg_path=root/'llm_embed_on.yaml'
                cfg_path.write_text(yaml.safe_dump(raw_cfg),encoding='utf-8')
                llm_on=load_llm_config(cfg_path)
                self.assertEqual(llm_on['fusion']['news_dim'],llm_on['panel']['projection_components']+8)
                llm_on['panel']['decision_lookback']=2
                with self.assertRaisesRegex(ValueError,'dimension differs'):
                    validate_panel_settings(panel,llm_on,axis)
                # Final acceptance replay succeeds on 0-component panel.
                data=SimpleNamespace(axis=axis,arrays={'mask':np.ones((len(axis.stock_uids),len(axis.dates)))},
                                     split=SimpleNamespace(lookback=2,steps=1))
                report=audit_panel(panel,data,llm,root/'features')
                self.assertTrue(report['ready'])
                self.assertEqual(report['projection']['fit_mode'],'disabled')
            finally:
                import gc
                del row
                panel.features.clear();panel.masks.clear();del panel
                gc.collect()

    def test_decoupled_news_branch_does_not_distort_sentiment_probs_with_age_or_zero_stats(self):
        torch.manual_seed(42);torch.set_num_threads(1)
        original=baseline.StockMixer(12,16,5,4,3)
        wrapper=StockMixerWithNews(original,news_dim=8,hidden_dim=8)
        branch=wrapper.branches['company']
        f_fresh=torch.tensor([[0.7,0.1,0.2,0.693,0.0,0.0,0.8,1.0]],dtype=torch.float32)
        f_aged=torch.tensor([[0.7,0.1,0.2,0.693,4.0,0.0,0.8,1.0]],dtype=torch.float32)
        n_fresh=branch._normalize_inputs(f_fresh)
        n_aged=branch._normalize_inputs(f_aged)
        # Sentiment probability slice stays exact and invariant to session age / zeroed inferred_share.
        self.assertTrue(torch.equal(n_fresh[:,:3],f_fresh[:,:3]))
        self.assertTrue(torch.equal(n_aged[:,:3],f_aged[:,:3]))
        self.assertAlmostEqual(float(n_aged[0,4]),0.8,places=6)
        self.assertEqual(float(n_aged[0,5]),0.0)
        # Zero-init and zero-mask invariants still hold bitwise for 8-dim wrapper.
        x=torch.rand(12,16,5);price=torch.rand(12,1)+.5
        news={k:torch.randn(12,8) for k in ('company_news','industry_news','market_news')}
        masks={k:torch.ones(12,1) for k in ('company_mask','industry_mask','market_mask')}
        self.assertTrue(torch.equal(original(x),wrapper(x,price,**news,**masks)))

    def test_zero_news_days_skip_optimizer_step_without_adam_momentum_drift(self):
        from types import SimpleNamespace
        from news_fusion.experiment import _batch_has_active_news
        # 1) Broadcast market mask and per-stock mask edge cases
        class FakePanel:
            def __init__(self,masks_by_day):
                self.masks_by_day=masks_by_day
            def decision(self,d):
                return self.masks_by_day[d]
        class FakeData:
            def __init__(self,price_mask):
                self.price_mask=price_mask
            def window(self,target):
                return None,None,None,self.price_mask
        zeros_broadcast=np.zeros((1,1),dtype=np.float32)
        ones_broadcast=np.ones((1,1),dtype=np.float32)
        stock_only_0=np.array([[1.0],[0.0]],dtype=np.float32)
        stock_only_1=np.array([[0.0],[1.0]],dtype=np.float32)
        zeros_stock=np.zeros((2,1),dtype=np.float32)
        panel=FakePanel({
            15:{'company_mask':zeros_stock,'industry_mask':zeros_stock,'market_mask':zeros_broadcast},
            16:{'company_mask':stock_only_0,'industry_mask':zeros_stock,'market_mask':zeros_broadcast},
            17:{'company_mask':stock_only_1,'industry_mask':zeros_stock,'market_mask':zeros_broadcast},
            18:{'company_mask':zeros_stock,'industry_mask':zeros_stock,'market_mask':ones_broadcast},
        })
        price_mask_only_1=np.array([[0.0],[1.0]],dtype=np.float32)
        price_mask_none=np.zeros((2,1),dtype=np.float32)
        data_only_1=FakeData(price_mask_only_1)
        data_none=FakeData(price_mask_none)
        # All zero masks -> False
        self.assertFalse(_batch_has_active_news(panel,data_only_1,16,('market','company')))
        # Active company news on stock 0, but stock 0 price window invalid -> False
        self.assertFalse(_batch_has_active_news(panel,data_only_1,17,('company',)))
        # Active company news on stock 1 with valid price window -> True for company, False for market-only
        self.assertTrue(_batch_has_active_news(panel,data_only_1,18,('company',)))
        self.assertFalse(_batch_has_active_news(panel,data_only_1,18,('market',)))
        # Active broadcast market news -> True when any stock valid, False when all stocks invalid
        self.assertTrue(_batch_has_active_news(panel,data_only_1,19,('market',)))
        self.assertFalse(_batch_has_active_news(panel,data_none,19,('market',)))
        # 2) Verify Adam step count & weights stay frozen across zero-news days when step is skipped
        torch.manual_seed(7);torch.set_num_threads(1)
        original=baseline.StockMixer(4,16,5,4,3)
        wrapper=StockMixerWithNews(original,news_dim=8,hidden_dim=4,enabled_channels=('market',),market_interaction='backbone_state')
        opt=torch.optim.Adam([p for p in wrapper.parameters() if p.requires_grad],lr=1e-2)
        x=torch.rand(4,16,5);price=torch.rand(4,1)+0.5;y=torch.randn(4,1)*0.02;pmask=torch.ones(4,1)
        # Active step: head/interaction receive gradients and update
        opt.zero_grad(set_to_none=True)
        pred=wrapper(x,price,market_news=torch.ones(1,8),market_mask=torch.ones(1,1))
        loss,*_=baseline.get_loss(pred,y,price,pmask,4,0.1)
        loss.backward();opt.step()
        after_active={k:v.clone() for k,v in wrapper.branches['market'].state_dict().items()}
        step_before=opt.state[wrapper.branches['market'].head.weight]['step'].clone()
        # Simulate zero-news day with no_grad (skip backward/step): weights and Adam step must stay bitwise identical
        with torch.no_grad():
            pred0=wrapper(x,price,market_news=torch.zeros(1,8),market_mask=torch.zeros(1,1))
            loss0,*_=baseline.get_loss(pred0,y,price,pmask,4,0.1)
        self.assertTrue(torch.isfinite(loss0))
        self.assertTrue(torch.equal(opt.state[wrapper.branches['market'].head.weight]['step'],step_before))
        for k,v in wrapper.branches['market'].state_dict().items():
            self.assertTrue(torch.equal(v,after_active[k]))


if __name__=='__main__':
    unittest.main()
