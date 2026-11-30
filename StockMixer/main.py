"""Config-driven retrace import, offline preparation, StockMixer training, test and prediction."""
if __name__ == '__main__':
    print('[START] 正在加载配置与离线数据模块；随后校验新闻快照，请稍候。', flush=True)

from news_fusion.launcher import main

if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, ImportError, KeyError) as error:
        raise SystemExit('StockMixer全流程停止：' + str(error)) from error
