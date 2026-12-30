# 最终实验报告排版说明

[`../REPORT.md`](../REPORT.md) 是唯一内容源，也是 GitHub 默认阅读入口；本目录只把同一份 Markdown 转为更适合打印/提交的版式，不重新计算或手改任何数据。

- [`build_report.py`](build_report.py)：读取 `REPORT.md`，生成带封面、目录、表格/图片样式和打印分页的独立 HTML。脚本只调整排版，不抓取网络资源。
- [`plant_disease_cnn_final_report.html`](plant_disease_cnn_final_report.html)：由上述脚本生成的最终 HTML；通过 `../report_assets/...` 相对路径引用报告附件，保持本目录与 `report_assets/` 的位置即可在浏览器离线查看。
- 最终 PDF：由同一 HTML 通过 Microsoft Edge（Chromium）Headless 的“打印为 PDF”生成，关闭浏览器页眉页脚。PDF/压缩包按仓库 `.gitignore` 属本地交付物，保存在仓库外 `plant-disease-cnn-final-delivery/`；GitHub 上始终可查看 Markdown 版及全部相对路径附件。

在仓库根目录重新生成 HTML（本地排版环境已有 `Markdown` Python 包，它不是训练运行依赖）：

```powershell
.\.venv\Scripts\python.exe final_report\build_report.py
```

PowerShell 下可用本机 Edge 重新打印（路径按安装位置调整）：

```powershell
$edge = 'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe'
$html = (Resolve-Path 'final_report\plant_disease_cnn_final_report.html').Path.Replace('\','/')
& $edge --headless=new --disable-gpu --no-first-run --disable-extensions --no-pdf-header-footer --print-to-pdf="$PWD\outputs\plant_disease_cnn_final_report.pdf" "file:///$html"
```

2026-12-30 最终校验：HTML 与 PDF 均含 6.4 验收状态、6.5 独立副本技术复验、第 7 章结论/局限和附录；PDF 24 页、12 张内嵌图，正文图片页为 9、10、11、12、13、14、16、17，未出现浏览器本地文件路径页眉。复验过程与精确结果从 [`../report_assets/reproduction/README.md`](../report_assets/reproduction/README.md) 开始阅读。
