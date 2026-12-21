# 数据分析方法 · 四次实验

本仓库提供可执行的实验脚本和汇总结果。课程数据、教师测试标签与预训练权重由使用者在本机准备。所有命令从相应子目录运行，建议使用独立工作副本，保存新一轮预测前先备份同名旧文件。

|实验|主要对照|评价与结果|
|---|---|---|
|Titanic 逻辑回归|全批量、随机、小批量与三组特征|五折 BGD 准确率 82.47%|
|Titanic KNN 与手写 MLP|4 个邻居数、4 种学习率、5 个种子|测试准确率 82.96% / 81.84%（种子 42）|
|长尾图像分类|人工特征、卷积、冻结表征与先验校准|合并折外 Macro-F1 0.7922，课程测试 0.6971|
|油温预测|模式还原、双尺度平滑、递归状态与模型组合|本地 MAE 0.6163，课程测试 0.6132|

## 准备

Windows、Python 3.12.6、CPU。建议使用虚拟环境。在根目录运行 pip install -r requirements.txt。仅运行前两项时，前五个包即可。独立实验的文件名存在重复，保持目录隔离。

## titanic

放入 titanic_student_train_polluted.csv 和 titanic_student_test_polluted.csv。

1. python logit.py 生成五折指标、loss.png、带字段名的 clean.csv 和每行一个标签的 pred.txt。种子 42。课堂旧版预测与本次五折重训分开计分。
2. 第二次实验另需教师授权的 titanic_teacher_test_ground_truth.csv，仅作评分。python titanic_pipeline.py 运行 KNN 和 NumPy 网络。
3. python check.py 重跑第二次实验并输出配对检验和种子 42 至 46 的结果。

## vision

保持 student_package 下 train、test 两个图片目录及 train.csv、sample_submission.csv。创建空目录 .work，依次执行以下命令。

    python cnn.py
    python features.py resnet18 128 224
    python features.py convnext 128 224
    python features.py dino 112 168 224
    python features.py dinobase 112 168
    python features.py dinoreg 112 168 224
    python clip_extract.py clip
    python clip_extract.py clip16
    python eval.py
    python repeat.py
    python audit.py
    python metrics.py

cnn.py 首先按 CSV 顺序建立 data.npz。特征提取前需在 .work 中准备以下官方权重。ResNet18、ConvNeXt Tiny 使用 torchvision ImageNet 权重，文件名 resnet18.pth、convnext.pth。DINOv2 的 ViT-S/14、ViT-B/14、ViT-S/14 with registers 分别命名为 dino.pth、dinobase.pth、dinoreg.pth。OpenAI CLIP 的 ViT-B/32、ViT-B/16 分别命名为 clip.pt、clip16.pt，官方代码置于 .work/CLIP-main。使用可信来源权重。

- [torchvision](https://github.com/pytorch/vision)
- [DINOv2](https://github.com/facebookresearch/dinov2)
- [CLIP](https://github.com/openai/CLIP)

eval.py 自动发现特征，缺少部分缓存时将改变候选集合。完整复现须核对七个骨干及各尺度。repeat.py 固定分类头再做分层五折，audit.py 执行 2000 次分层重采样，metrics.py 绘制混淆矩阵及案例。主划分种子 2026，复核种子 1487。模型筛选用的折外分数与教师盲测分开报告。

## oil

将 train_x.npy、train_y.npy、test_x.npy、sample_submission.csv 放入“学生包”子目录。各样本独立处理。前 12500 条训练，随后 600 条拟合组合权重，最后 573 条比较。按序执行：

    python fir.py
    python deep.py
    python delay.py
    python recurrent.py 11
    python cascade.py 23
    python export2.py
    python compare.py

保留训练产生的所有检查点。export2.py 对五组末三个检查点做凸组合并校验 submission_v2.csv。compare.py 输出各阶段及切换子组的误差，生成 oil.png。不同硬件、数值库和权重版本可能影响末位数字。

## 补充实验

在各实验目录完成上文的数据准备后运行。输出仅保存在本地。

|目录|命令|结果|
|---|---|---|
|titanic|python diagnostics.py|10次分层五折消融、177个参数的中心差分、投票分组与距离权重对照，输出 splits.png|
|vision|python transitions.py|基于 .work/data.npz 与 .work/predictions.npz 统计三组类别、预测变化与配对重采样区间，输出 classes.png|
|oil|python risks.py|使用已保存的15个检查点残差和验证标签，比较分位误差与模式切换，输出 cases.png|

diagnostics.py 会导入并运行原始脚本，重新生成同名结果。请在新的实验副本中执行。油温组合采用默认数值库线程设置，优化权重的末位可能随平台略有变化。
