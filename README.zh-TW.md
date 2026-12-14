# ml-quant-trading

Languages: [English](README.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md)

> 本文為中文摘要，完整內容請參閱 [English README](README.md)。

> **機器學習增強的多因子量化交易**——採用偏差修正的橫截面投資組合最佳化方法。
>
> [arXiv:2507.07107](https://arxiv.org/abs/2507.07107) &nbsp;|&nbsp; Yimin Du，2025

[在 Colab 試用](https://colab.research.google.com/github/initial-d/ml-quant-trading/blob/main/notebooks/quickstart_colab.ipynb)
· [查看研究邊界](docs/research_card.md)
· [閱讀論文](https://arxiv.org/abs/2507.07107)
· [引用資訊](CITATION.cff)

Demo 使用合成資料；[公開資料驗證看板](docs/validation_dashboard.md)保留舊版結果及其協議限制。
看板中的 2026 年 7 月數字尚未依修正後的遮罩與訊號日期可用性規則重驗，
不代表目前版本的驗證成績。

[互動實驗](https://initial-d.github.io/ml-quant-trading/explorer.html) · [20 檔 ETF 成本案例](docs/validation_yfinance_cross_market_5_20261206.md#follow-up-for-issue-22-20-etfs-2026-12-13) · [合成資料對照](docs/benchmarking.md#matched-controls)

這些是論文發表後的工程驗證，未重現論文的 A 股實證結果。升級到 0.5.0 後，請重新執行舊版公開資料驗證。

## 專案概述

`ml-quant-trading` 是一套簡潔、方便 fork 的端到端 A 股量化研究系統。程式碼庫整合了張量因子引擎、213 維因子庫、偏差修正、ML baseline、Markowitz 投資組合最佳化、向量化回測、synthetic 與公開資料示範，以及 CI、測試與 benchmark 工具，適合重現及延伸多因子量化研究。

## 研究與教學用途聲明

> **僅供研究與教學使用。** 本專案不構成金融或投資建議，也不是可直接用於實盤交易的正式交易系統。回測結果不代表真實交易表現，並會受到資料品質、交易成本、滑價及建模假設等因素影響。所有結果均應視為研究驗證，而非已證實的樣本外績效或可部署 alpha。已知限制請參閱 [Reality Check](docs/reality_check.md)。

## 核心模組

| 模組 | 功能 |
|------|------|
| `features.tensor_factors` | 帶有 mask 的 GPU 向量化基礎運算子（`rank`、`corr`、`ewma`、`ts_*`） |
| `features.legacy_factors` | 204 個手工建構的 alpha 因子（請參閱[因子手冊](docs/factor_handbook.md)） |
| `features.alpha101` | Alpha101 風格的公式化因子 |
| `features.neutralize` | 橫截面與產業中性化 |
| `features.bias` | 漲停、跌停與停牌偏差修正 |
| `training.augment` | GBM 資料增強 |
| `models.nets` | MLP / Transformer |
| `models.losses` | AdjMSE、IC、RankIC loss |
| `portfolio.markowitz` | 橫截面 Markowitz 最佳化（收縮共變異數、禁止放空） |
| `backtest.engine` | 向量化回測，輸出 Sharpe / IC / IR / DD 等指標 |

因子庫共包含 **213 個因子**：9 個精選 Alpha101 公式及 204 個手工建構的 legacy 因子。完整說明請參閱[因子手冊](docs/factor_handbook.md)。

## 資料來源

| 資料來源 | 市場 | 存取方式 | 說明 |
|----------|------|----------|------|
| [AkShare](https://akshare.akfamily.xyz/) | A 股 | 公開、無需 API Key | 零鑑權載入器；上游介面可能變更或限流 |
| [Baostock](http://baostock.com) | A 股 | 免費註冊 | 專案支援的 A 股資料載入器，需要帳號 |
| [yfinance](https://pypi.org/project/yfinance/) | 美股 / ETF | 公開存取，有速率限制 | 用於公開資料驗證與跨市場範例 |
| Synthetic | 不適用 | 零設定 | 以固定 seed 決定性產生的 GBM panel，用於 pipeline 冒煙測試 |

本程式碼庫不會重新散布市場資料。AkShare、Baostock 與 yfinance 資料會透過載入腳本依需求下載；Synthetic 資料則根據固定 seed 決定性產生。

## 快速開始

```bash
python -m pip install mlquantx

# Synthetic 冒煙測試，無需行情帳號
mlquant demo
```

Demo 會在 `artifacts/small/` 產生 Markdown 與 JSON 報告，用來檢查端到端工程流程，
不能用來推論投資績效。舊版本使用者可先執行
`python -m pip install --upgrade mlquantx`；v0.4.1 將漲跌停觀測在滾動因子計算前遮罩，
並修正跨停牌的收益計算。舊版 A 股或含停牌報告應重新執行。
這是正確性修正，並非新增收益證據。可閱讀
[四天數字算例](https://initial-d.github.io/ml-quant-trading/mask-first-example.zh-CN.html)
並在 [Colab 重現](https://colab.research.google.com/github/initial-d/ml-quant-trading/blob/main/notebooks/mask_first_colab.ipynb)。

準備修改因子、模型、資料來源或回測假設時，請切換到原始碼模式：

```bash
git clone https://github.com/initial-d/ml-quant-trading.git
cd ml-quant-trading
python -m pip install -e '.[dev]'
```

### 公開資料驗證（選用）

先安裝公開資料載入器：`python -m pip install 'mlquantx[data]'`（原始碼開發安裝 `.[dev]` 已包含）。

輕量範例請開啟 [`notebooks/public_factor_ic.ipynb`](notebooks/public_factor_ic.ipynb)。如需執行規模較大的 yfinance walk-forward 驗證：

```bash
python scripts/public_data_validation.py \
  --source yfinance \
  --preset us-large-100 \
  --max-tickers 100
```

執行方式與輸出說明請參閱 [Public-Data Validation](docs/public_data_validation.md)。這些結果僅用於驗證診斷，不是交易建議。

## 關鍵文件

- [英文 README](README.md)
- [Reality Check and Validation Status](docs/reality_check.md)
- [Public-Data Validation](docs/public_data_validation.md)
- [Public-Data Mini Reproduction](docs/public_data_mini_reproduction.md)
- [Architecture Overview](docs/architecture.md)
- [Factor Handbook（因子手冊）](docs/factor_handbook.md)
- [FAQ](docs/faq.md)
- [Contributing Guide](CONTRIBUTING.md)

## 引用

若本專案對你的研究有所幫助，請引用：

```bibtex
@article{du2025mlquant,
  title  = {Machine Learning Enhanced Multi-Factor Quantitative Trading:
            A Cross-Sectional Portfolio Optimization Approach with Bias Correction},
  author = {Du, Yimin},
  journal= {arXiv preprint arXiv:2507.07107},
  year   = {2025},
  url    = {https://arxiv.org/abs/2507.07107}
}
```

## License

本專案採用 MIT License，詳見 [`LICENSE`](LICENSE)。
