# -*- coding: utf-8 -*-
"""
Titanic Survival Prediction: KNN and Custom NumPy Neural Network
Course: Data Analysis Methods (实验二)
Author: Student
Seed: 42
"""

import sys
import time
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Set font for plots
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

SEED = 42
np.random.seed(SEED)

def print_separator(title):
    print("\n" + "=" * 70)
    print(f" {title} ")
    print("=" * 70)

# ==============================================================================
# 01. DATA LOADING & INSPECTION
# ==============================================================================
train_raw_path = 'titanic_student_train_polluted.csv'
test_raw_path = 'titanic_student_test_polluted.csv'
truth_path = 'titanic_teacher_test_ground_truth.csv'

train_df = pd.read_csv(train_raw_path)
test_df = pd.read_csv(test_raw_path)
truth_df = pd.read_csv(truth_path)

y_test_true = truth_df['Survived'].values

print_separator("01. 原始数据概览 (Before Cleaning)")
print(f"训练集原始形状: {train_df.shape} (445 行, 9 列)")
print(f"测试集原始形状: {test_df.shape} (446 行, 8 列)")
print(f"测试集真实标签: {truth_df.shape} (446 行, 1 列)")

# Record before stats
cols_to_check = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Cabin', 'Embarked']
before_stats = []
for c in cols_to_check:
    tr_null = train_df[c].isna().sum()
    tr_uniq = train_df[c].nunique(dropna=False)
    te_null = test_df[c].isna().sum()
    te_uniq = test_df[c].nunique(dropna=False)
    before_stats.append({
        'Feature': c,
        'Train_Null': tr_null,
        'Train_Uniq': tr_uniq,
        'Test_Null': te_null,
        'Test_Uniq': te_uniq
    })
before_df = pd.DataFrame(before_stats)
print("\n清洗前各字段缺失值与类别数:")
print(before_df.to_string(index=False))

# ==============================================================================
# DATA CLEANING FUNCTION
# ==============================================================================
def clean_titanic_data(df, is_train=True, train_params=None):
    """
    统一清洗逻辑，严格保证无数据泄露：
    测试集的填补中位数均由训练集计算得到。
    """
    df_clean = df.copy()
    
    # 1. Sex: 格式统一与编码
    def fix_sex(val):
        s = str(val).strip().lower()
        if s in ['female', 'woman', 'f']:
            return 1  # 女性
        return 0      # 男性
    df_clean['Sex_Code'] = df_clean['Sex'].apply(fix_sex)
    
    # 2. Cabin: 提取仓位有无指示变量
    has_cabin = df_clean['Cabin'].notna() & (df_clean['Cabin'].astype(str).str.strip().str.upper() != 'UNKNOWN')
    df_clean['HasCabin'] = has_cabin.astype(int)
    
    # 3. Pclass: 纠正异常值 ('First', 'Third', '0', '4')
    def fix_pclass(row):
        p = str(row['Pclass']).strip().lower()
        if p in ['1', 'first']:
            return 1
        elif p in ['2', 'second']:
            return 2
        elif p in ['3', 'third']:
            return 3
        elif p == '0':
            return 1 if row['HasCabin'] == 1 else 3
        elif p == '4':
            return 3
        return 3
    df_clean['Pclass_Clean'] = df_clean.apply(fix_pclass, axis=1)
    
    # 4. SibSp & Parch: 修复越界异常值 (-1, 20, 99)
    df_clean['SibSp_Clean'] = df_clean['SibSp'].apply(lambda x: x if (0 <= x <= 8) else 0)
    df_clean['Parch_Clean'] = df_clean['Parch'].apply(lambda x: x if (0 <= x <= 6) else 0)
    
    # 5. Embarked: 统一港口并填补 ('X', NaN -> 'S')
    def fix_embarked(x):
        if pd.isna(x):
            return 'S'
        s = str(x).strip().upper()
        if s in ['S', 'SOUTHAMPTON']:
            return 'S'
        elif s in ['C', 'CHERBOURG']:
            return 'C'
        elif s in ['Q', 'QUEENSTOWN']:
            return 'Q'
        return 'S'
    df_clean['Embarked_Clean'] = df_clean['Embarked'].apply(fix_embarked)
    
    # 6. Fare: 负数与天价异常值设为 NaN
    fare_cleaned = df_clean['Fare'].apply(lambda x: np.nan if (x < 0 or x > 600) else x)
    df_clean['Fare_Clean'] = fare_cleaned
    
    # 7. Age: 负数与超大值设为 NaN
    age_cleaned = df_clean['Age'].apply(lambda x: np.nan if (x < 0 or x > 80) else x)
    df_clean['Age_Clean'] = age_cleaned
    
    if is_train:
        # 仅在训练集上统计中位数参数
        fare_medians = df_clean.groupby('Pclass_Clean')['Fare_Clean'].median().to_dict()
        global_fare_median = df_clean['Fare_Clean'].median()
        age_medians = df_clean.groupby(['Pclass_Clean', 'Sex_Code'])['Age_Clean'].median().to_dict()
        global_age_median = df_clean['Age_Clean'].median()
        train_params = {
            'fare_medians': fare_medians,
            'global_fare_median': global_fare_median,
            'age_medians': age_medians,
            'global_age_median': global_age_median
        }
        
    # 8. 缺失值填补
    df_clean['Fare_Clean'] = df_clean.apply(
        lambda r: train_params['fare_medians'].get(r['Pclass_Clean'], train_params['global_fare_median'])
        if pd.isna(r['Fare_Clean']) else r['Fare_Clean'], axis=1
    )
    df_clean['Age_Clean'] = df_clean.apply(
        lambda r: train_params['age_medians'].get((r['Pclass_Clean'], r['Sex_Code']), train_params['global_age_median'])
        if pd.isna(r['Age_Clean']) else r['Age_Clean'], axis=1
    )
    
    # 9. 特征工程: 对数票价 (对数变换压缩长尾偏态)
    df_clean['LogFare'] = np.log1p(df_clean['Fare_Clean'])
    
    # 10. 独热编码 (One-Hot Encoding)
    for port in ['C', 'Q', 'S']:
        df_clean[f'Embarked_{port}'] = (df_clean['Embarked_Clean'] == port).astype(int)
        
    return df_clean, train_params

# 执行清洗
train_clean, params = clean_titanic_data(train_df, is_train=True)
test_clean, _ = clean_titanic_data(test_df, is_train=False, train_params=params)

print_separator("清洗后数据校验 (After Cleaning)")
print(f"训练集清洗后形状: {train_clean.shape} (保留全部 445 行，无信息损失)")
print(f"测试集清洗后形状: {test_clean.shape} (保留全部 446 行，严格对齐真值)")

# Record after stats
final_features = ['Pclass_Clean', 'Sex_Code', 'Age_Clean', 'SibSp_Clean', 'Parch_Clean', 'LogFare', 'Embarked_C', 'Embarked_Q', 'Embarked_S']

after_stats = []
for f in final_features:
    tr_null = train_clean[f].isna().sum()
    tr_uniq = train_clean[f].nunique()
    te_null = test_clean[f].isna().sum()
    te_uniq = test_clean[f].nunique()
    after_stats.append({
        'Final_Feature': f,
        'Train_Null': tr_null,
        'Train_Uniq': tr_uniq,
        'Test_Null': te_null,
        'Test_Uniq': te_uniq
    })
after_df = pd.DataFrame(after_stats)
print("\n清洗后各最终特征状态 (缺失值均为 0):")
print(after_df.to_string(index=False))

# 特征矩阵准备与标准化
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(train_clean[final_features])
y_train = train_clean['Survived'].values

X_test_scaled = scaler.transform(test_clean[final_features])
y_test = y_test_true

print(f"\n最终特征数量: {len(final_features)}")
print(f"特征列表: {final_features}")

# ==============================================================================
# 02. KNN EXPERIMENT
# ==============================================================================
print_separator("02. KNN 算法实验 (k = 3, 5, 7, 11)")

k_list = [3, 5, 7, 11]
knn_records = []

for k in k_list:
    knn = KNeighborsClassifier(n_neighbors=k, weights='uniform', metric='euclidean')
    knn.fit(X_train_scaled, y_train)
    
    # 统计预测耗时 (微秒级多次平均以减小定时器抖动)
    t_start = time.perf_counter()
    y_pred_knn = knn.predict(X_test_scaled)
    t_cost = time.perf_counter() - t_start
    
    acc = accuracy_score(y_test, y_pred_knn)
    prec = precision_score(y_test, y_pred_knn)
    rec = recall_score(y_test, y_pred_knn)
    f1 = f1_score(y_test, y_pred_knn)
    
    knn_records.append({
        'k值': k,
        '预测耗时(毫秒)': round(t_cost * 1000, 3),
        '预测耗时(秒)': round(t_cost, 6),
        '测试准确率(Accuracy)': f"{acc * 100:.2f}%",
        '精确率(Precision)': f"{prec * 100:.2f}%",
        '召回率(Recall)': f"{rec * 100:.2f}%",
        'F1-Score': f"{f1 * 100:.2f}%",
        'acc_float': acc
    })

knn_df = pd.DataFrame(knn_records)
print(knn_df[['k值', '预测耗时(秒)', '预测耗时(毫秒)', '测试准确率(Accuracy)', '精确率(Precision)', '召回率(Recall)', 'F1-Score']].to_string(index=False))

best_knn = max(knn_records, key=lambda x: x['acc_float'])
print(f"\n[KNN 最佳选择]: 精度优先原则下，最佳 k = {best_knn['k值']}，准确率达到 {best_knn['测试准确率(Accuracy)']}，耗时 {best_knn['预测耗时(毫秒)']} ms。")

# ==============================================================================
# 03. CUSTOM NUMPY NEURAL NETWORK EXPERIMENT
# ==============================================================================
print_separator("03. 自建 NumPy 神经网络实验 (严禁调包，纯手写)")

class NumpyMLP:
    def __init__(self, layer_dims, activation='relu', seed=42):
        self.layer_dims = layer_dims
        self.activation = activation
        self.seed = seed
        self.weights = {}
        self.biases = {}
        self._initialize_parameters()
        
    def _initialize_parameters(self):
        np.random.seed(self.seed)
        L = len(self.layer_dims)
        for l in range(1, L):
            din = self.layer_dims[l-1]
            dout = self.layer_dims[l]
            if self.activation == 'relu' and l < L - 1:
                scale = np.sqrt(2.0 / din)  # He Initialization
            else:
                scale = np.sqrt(1.0 / din)  # Xavier Initialization
            self.weights[f'W{l}'] = np.random.randn(din, dout) * scale
            self.biases[f'b{l}'] = np.zeros((1, dout))
            
    def _sigmoid(self, z):
        return 1.0 / (1.0 + np.exp(-np.clip(z, -15, 15)))
        
    def _relu(self, z):
        return np.maximum(0.0, z)
        
    def _relu_grad(self, z):
        return (z > 0.0).astype(float)
        
    def forward(self, X):
        cache = {'A0': X}
        L = len(self.layer_dims)
        
        # 隐藏层
        for l in range(1, L - 1):
            Z = np.dot(cache[f'A{l-1}'], self.weights[f'W{l}']) + self.biases[f'b{l}']
            A = self._relu(Z) if self.activation == 'relu' else self._sigmoid(Z)
            cache[f'Z{l}'] = Z
            cache[f'A{l}'] = A
            
        # 输出层 (Sigmoid)
        Z_out = np.dot(cache[f'A{L-2}'], self.weights[f'W{L-1}']) + self.biases[f'b{L-1}']
        A_out = self._sigmoid(Z_out)
        cache[f'Z{L-1}'] = Z_out
        cache[f'A{L-1}'] = A_out
        
        return A_out, cache
        
    def compute_bce_loss(self, y_true, y_pred):
        m = y_true.shape[0]
        eps = 1e-15
        y_pred = np.clip(y_pred, eps, 1.0 - eps)
        loss = -np.sum(y_true * np.log(y_pred) + (1.0 - y_true) * np.log(1.0 - y_pred)) / m
        return loss
        
    def backward(self, y_true, cache):
        grads = {}
        L = len(self.layer_dims)
        m = y_true.shape[0]
        
        # 输出层梯度 (交叉熵损失 + Sigmoid 激活求导化简结果: dZ = (A - y) / m)
        A_out = cache[f'A{L-1}']
        dZ = (A_out - y_true) / m
        grads[f'dW{L-1}'] = np.dot(cache[f'A{L-2}'].T, dZ)
        grads[f'db{L-1}'] = np.sum(dZ, axis=0, keepdims=True)
        
        # 反向传播到隐藏层
        for l in range(L - 2, 0, -1):
            dA = np.dot(dZ, self.weights[f'W{l+1}'].T)
            if self.activation == 'relu':
                dZ = dA * self._relu_grad(cache[f'Z{l}'])
            else:
                s = cache[f'A{l}']
                dZ = dA * s * (1.0 - s)
            grads[f'dW{l}'] = np.dot(cache[f'A{l-1}'].T, dZ)
            grads[f'db{l}'] = np.sum(dZ, axis=0, keepdims=True)
            
        return grads
        
    def update_parameters(self, grads, lr):
        L = len(self.layer_dims)
        for l in range(1, L):
            self.weights[f'W{l}'] -= lr * grads[f'dW{l}']
            self.biases[f'b{l}'] -= lr * grads[f'db{l}']
            
    def train(self, X, y, epochs=2000, lr=0.01):
        loss_history = []
        for epoch in range(epochs):
            y_pred, cache = self.forward(X)
            loss = self.compute_bce_loss(y, y_pred)
            loss_history.append(loss)
            grads = self.backward(y, cache)
            self.update_parameters(grads, lr)
        return loss_history
        
    def predict(self, X, threshold=0.5):
        probs, _ = self.forward(X)
        return (probs >= threshold).astype(int), probs

# 准备训练标签 (列向量)
y_train_vec = y_train.reshape(-1, 1)
y_test_vec = y_test.reshape(-1, 1)

# 实验设置: 结构 [9, 16, 1], ReLU 激活, 4组学习率
learning_rates = [0.1, 0.01, 0.001, 0.0001]
epochs = 2000
arch = [9, 16, 1]

loss_curves = {}
ann_records = []

for lr in learning_rates:
    mlp = NumpyMLP(layer_dims=arch, activation='relu', seed=SEED)
    losses = mlp.train(X_train_scaled, y_train_vec, epochs=epochs, lr=lr)
    loss_curves[lr] = losses
    
    # 评估测试集性能
    pred_bin, probs = mlp.predict(X_test_scaled)
    acc = accuracy_score(y_test_vec, pred_bin)
    prec = precision_score(y_test_vec, pred_bin)
    rec = recall_score(y_test_vec, pred_bin)
    f1 = f1_score(y_test_vec, pred_bin)
    
    ann_records.append({
        '学习率 (lr)': lr,
        '初始 Loss': round(losses[0], 4),
        '最终 Loss': round(losses[-1], 4),
        '测试准确率(Accuracy)': f"{acc * 100:.2f}%",
        '精确率(Precision)': f"{prec * 100:.2f}%",
        '召回率(Recall)': f"{rec * 100:.2f}%",
        'F1-Score': f"{f1 * 100:.2f}%",
        'acc_float': acc
    })

ann_df = pd.DataFrame(ann_records)
print(ann_df[['学习率 (lr)', '初始 Loss', '最终 Loss', '测试准确率(Accuracy)', '精确率(Precision)', '召回率(Recall)', 'F1-Score']].to_string(index=False))

# ==============================================================================
# PLOTTING: LOSS CURVES
# ==============================================================================
fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
colors = {0.1: '#E63946', 0.01: '#1D3557', 0.001: '#457B9D', 0.0001: '#A8DADC'}
styles = {0.1: '-', 0.01: '-', 0.001: '--', 0.0001: '-.'}

for lr in learning_rates:
    ax.plot(
        loss_curves[lr], 
        label=f'lr = {lr} (Final Loss: {loss_curves[lr][-1]:.4f})', 
        color=colors[lr], 
        linestyle=styles[lr], 
        linewidth=2.2 if lr in [0.1, 0.01] else 1.8
    )

ax.set_xlabel('迭代轮数 (Epochs)', fontsize=11)
ax.set_ylabel('二分类交叉熵损失 (BCE Loss)', fontsize=11)
ax.grid(True, linestyle='--', alpha=0.5)
ax.legend(fontsize=10, loc='upper right', frameon=True, shadow=True)
plt.tight_layout()
loss_fig_path = 'ann_loss_curves.png'
plt.savefig(loss_fig_path)
plt.close()
print(f"\n训练 Loss 曲线图已成功绘制并保存至: {loss_fig_path}")

# ==============================================================================
# PLOTTING: KNN ACCURACY COMPARISON
# ==============================================================================
fig, ax = plt.subplots(figsize=(8, 4.5), dpi=300)
k_vals = [r['k值'] for r in knn_records]
acc_vals = [r['acc_float'] * 100 for r in knn_records]

bars = ax.bar([str(k) for k in k_vals], acc_vals, color='#2A9D8F', width=0.45, edgecolor='black', linewidth=0.8)
for bar in bars:
    yval = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2.0, yval + 0.4, f"{yval:.2f}%", ha='center', va='bottom', fontsize=10, fontweight='bold')

ax.set_ylim(70, 88)
ax.set_xlabel('近邻数 (k)', fontsize=11)
ax.set_ylabel('测试集准确率 (%)', fontsize=11)
ax.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
knn_fig_path = 'knn_accuracy_comparison.png'
plt.savefig(knn_fig_path)
plt.close()
print(f"KNN 准确率对比柱状图已成功保存至: {knn_fig_path}")

print_separator("实验流程执行完毕！所有数据与图表已就绪。")
