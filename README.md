# 犬只行为标注与模型误差分析

我从公开数据集中挑了 20 段犬只视频，重新标注了行走、坐姿、趴卧、进食 / 饮水四类行为，再用一个简单的姿态模型检查哪些片段容易判断错。这个项目主要想回答一个具体问题：**只看犬只姿态，能不能分清它是在趴着，还是在进食？**

结果很直接：20 段里有 18 段可以给出明确标签，2 段留待复核。在这 18 段上，模型预测与人工标签一致 7 段；4 段进食 / 饮水视频都没有判对。样本少、标注者只有一人，这些数字只用于找问题，不能当作正式准确率。

**[阅读项目报告：过程、具体误判和下一步](REPORT.md)**

## 仓库内容

- `data/`：视频清单、人工标注、训练清单和这次测试的预测结果。
- `app.py`、`index.html`：本地标注页；`audit.py`：检查数据与标注。
- `baseline_pose.py`、`evaluate_predictions.py`：姿态基线和结果对照。
- `download_assets.py`：从原数据集下载视频或姿态文件，仓库本身不存放这些素材。

## 本地查看

需要 Python 3.10 或更新版本。在仓库目录运行：

```bash
python download_assets.py --videos
python app.py
```

标注页地址是 `http://127.0.0.1:8765/`。如要重新运行姿态基线：

```bash
python -m pip install numpy
python download_assets.py --pose
python baseline_pose.py
python evaluate_predictions.py --provisional data/predictions_pose_baseline.csv
```

视频与姿态文件来自 [PRS Group 28 数据集](https://huggingface.co/datasets/melodyyyyy123/PRS-Group28-data)。原数据集将清单、标注和姿态序列以 CC BY 4.0 发布；视频片段受原始来源条款约束，仅供非商业研究和教育使用。下载前请阅读原数据集说明。
