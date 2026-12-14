# 宠物行为识别：数据标注与模型测试

用一组犬只视频演示 AI 数据工作的完整流程：**制定标注规则 → 检查数据质量 → 测试模型 → 分析错误**。

## 项目做了什么

| 环节 | 内容 |
| --- | --- |
| 数据标注 | 从公开数据集中选取 20 段视频，按行走、坐姿、趴卧、进食 / 饮水四类重新标注，并记录夜视、遮挡、多犬等场景。 |
| 质量检查 | 制作本地标注页和自动检查脚本，发现描述与标签不一致、目标犬不明确等问题；18 段标为确定，2 段保留待复核。 |
| 模型测试 | 用独立犬只的姿态数据建立简单基线，检查预测与人工标签的差异，并定位进食场景的识别短板。 |

**初步发现：**模型在进食 / 饮水场景中出现明显误判。仅靠犬只姿态看不到食物和食盆等关键线索；后续计划加入周边画面信息，并增加进食样本。本次只有单人标注和小规模测试，结果仅用于排错，**不作为正式模型准确率**；具体数字见[技术记录](docs/PROJECT_REPORT.md)。

## 快速运行

需要 Python 3.10 或更新版本。在项目目录中运行：

```bash
python download_videos.py  # 从原始数据集下载视频；视频不存放在本仓库
python app.py              # 打开 http://127.0.0.1:8765 进行标注
python audit.py            # 检查视频与标注质量
```

如需复现姿态基线测试：

```bash
python -m pip install numpy
python baseline_pose.py
python evaluate_predictions.py --provisional data/predictions_pose_baseline.csv
```

`skeletons/` 包含公开数据集提供的姿态序列。标注规则见 [docs/LABELING_GUIDE.md](docs/LABELING_GUIDE.md)，方法和限制见 [docs/PROJECT_REPORT.md](docs/PROJECT_REPORT.md)。

## 数据来源与使用

视频、来源标签和姿态序列来自 [PRS Group 28 数据集](https://huggingface.co/datasets/melodyyyyy123/PRS-Group28-data)。该数据集的标注、清单和姿态序列采用 CC BY 4.0；视频摘录仍受各原始来源的条款约束，仅供非商业研究与教育使用。因此本仓库只提供代码、标注、清单、姿态数据和测试结果，**不重新分发视频**。下载或使用视频前请阅读原数据集的许可说明。
