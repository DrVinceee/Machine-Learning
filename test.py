# -*- coding: utf-8 -*-
"""
多模型分类性能评估（含 DCA, CIC, ROC, 校准曲线, 混淆矩阵）
Author: Vincent
Date: 2025-11
"""

# =============================
# 环境配置
# =============================
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    roc_curve, auc, confusion_matrix,
    ConfusionMatrixDisplay, precision_score, accuracy_score,
    recall_score, f1_score
)
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier
)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier

# 中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


# =============================
# 自定义函数
# =============================

def calculate_dca(y_true, y_prob, thresholds):
    """Decision Curve Analysis"""
    net_benefit = []
    n = len(y_true)
    for thresh in thresholds:
        y_pred = (y_prob >= thresh).astype(int)
        tp = np.sum((y_true == 1) & (y_pred == 1))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        nb = tp / n - fp / n * (thresh / (1 - thresh))
        net_benefit.append(nb)
    return np.array(net_benefit)


def calculate_cic(y_prob, thresholds):
    """Clinical Impact Curve"""
    return np.array([np.mean(y_prob >= t) for t in thresholds])


# =============================
# 数据加载与预处理
# =============================
data_path = r"C:\Users\hyy\Desktop\示例数据.xlsx"
sheet_name = '示例数据'
data = pd.read_excel(data_path, sheet_name=sheet_name)

features = ['指标1', '指标2', '指标3', '指标4', '指标5', '指标6']
X = data[features]
y = data['结局']

print("缺失值统计:")
print(data[features + ['结局']].isnull().sum())

# 缺失值填充
for col in features:
    if data[col].isnull().any():
        data[col].fillna(data[col].median(), inplace=True)
if data['结局'].isnull().any():
    data['结局'].fillna(data['结局'].mode()[0], inplace=True)

# 标准化
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 训练/测试划分
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.3, random_state=2025, stratify=y)

print(f"训练集大小: {X_train.shape}, 测试集大小: {X_test.shape}")
print(f"正负样本比例 - 训练集: {np.bincount(y_train)}, 测试集: {np.bincount(y_test)}")


# =============================
# 模型配置
# =============================
models = {
    'LogisticRegression': LogisticRegression(max_iter=500),
    'SVM': SVC(probability=True, kernel='rbf'),
    'KNN': KNeighborsClassifier(n_neighbors=5),
    'NaiveBayes': GaussianNB(),
    'DecisionTree': DecisionTreeClassifier(random_state=2025),
    'RandomForest': RandomForestClassifier(n_estimators=200, random_state=2025),
    'GradientBoosting': GradientBoostingClassifier(random_state=2025),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=2025),
    'LightGBM': LGBMClassifier(random_state=2025),
    'MLP': MLPClassifier(max_iter=500, random_state=2025)
}

results = {}
thresholds = np.linspace(0.01, 0.99, 50)

# =============================
# 模型训练与评估
# =============================
for model_name, model in models.items():
    try:
        model.fit(X_train, y_train)
        y_prob = model.predict_proba(X_test)[:, 1]

        # ROC & AUC
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)

        # DCA / CIC
        dca = calculate_dca(y_test, y_prob, thresholds)
        cic = calculate_cic(y_prob, thresholds)

        # 校准曲线
        prob_true, prob_pred = calibration_curve(y_test, y_prob, n_bins=10, strategy='quantile')

        # 混淆矩阵（0.5阈值）
        y_pred_binary = (y_prob >= 0.5).astype(int)
        cm = confusion_matrix(y_test, y_pred_binary)

        # 基本指标
        results[model_name] = {
            'model': model,
            'roc': (fpr, tpr, roc_auc),
            'dca': dca,
            'cic': cic,
            'calibration': (prob_true, prob_pred),
            'cm': cm,
            'accuracy': accuracy_score(y_test, y_pred_binary),
            'precision': precision_score(y_test, y_pred_binary, zero_division=0),
            'recall': recall_score(y_test, y_pred_binary),
            'f1': f1_score(y_test, y_pred_binary)
        }

        print(f"{model_name} ✅ 训练完成 | AUC={roc_auc:.3f} | ACC={results[model_name]['accuracy']:.3f}")

    except Exception as e:
        print(f"{model_name} ❌ 训练失败: {e}")


# =============================
# 输出目录
# =============================
output_dir = r"C:\Users\hyy\Desktop\Results结果-comp"
os.makedirs(output_dir, exist_ok=True)


# =============================
# 单模型可视化
# =============================
def plot_model_evaluation(model_name, save_path=output_dir):
    if model_name not in results:
        print(f"跳过 {model_name}")
        return

    data = results[model_name]
    fpr, tpr, auc_val = data['roc']
    prob_true, prob_pred = data['calibration']

    # --- DCA ---
    plt.figure(figsize=(8, 6))
    plt.plot(thresholds, data['dca'], label=f'{model_name}', lw=2)
    plt.plot(thresholds, np.zeros_like(thresholds), 'k--')
    plt.xlabel('阈值概率')
    plt.ylabel('净获益')
    plt.title(f'{model_name} - DCA曲线')
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{save_path}/{model_name}_DCA.png", dpi=300)
    plt.close()

    # --- CIC ---
    plt.figure(figsize=(8, 6))
    plt.plot(thresholds, data['cic'], lw=2)
    plt.xlabel('风险阈值')
    plt.ylabel('高风险比例')
    plt.title(f'{model_name} - CIC曲线')
    plt.tight_layout()
    plt.savefig(f"{save_path}/{model_name}_CIC.png", dpi=300)
    plt.close()

    # --- ROC ---
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, lw=2, label=f'{model_name} (AUC={auc_val:.3f})')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('假阳性率')
    plt.ylabel('真阳性率')
    plt.title(f'{model_name} - ROC曲线')
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{save_path}/{model_name}_ROC.png", dpi=300)
    plt.close()

    # --- 校准曲线 ---
    plt.figure(figsize=(8, 6))
    plt.plot(prob_pred, prob_true, 'o-', label=model_name)
    plt.plot([0, 1], [0, 1], 'k:', label='完美校准')
    plt.xlabel('预测概率')
    plt.ylabel('真实概率')
    plt.title(f'{model_name} - 校准曲线')
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{save_path}/{model_name}_Cal.png", dpi=300)
    plt.close()

    # --- 混淆矩阵 ---
    plt.figure(figsize=(6, 6))
    ConfusionMatrixDisplay(data['cm']).plot(cmap='Blues')
    plt.title(f'{model_name} - 混淆矩阵')
    plt.tight_layout()
    plt.savefig(f"{save_path}/{model_name}_CM.png", dpi=300)
    plt.close()


for name in results.keys():
    plot_model_evaluation(name)


# =============================
# 组合可视化
# =============================
def plot_combined(save_path=output_dir):
    # ROC
    plt.figure(figsize=(10, 8))
    for name in results:
        fpr, tpr, auc_val = results[name]['roc']
        plt.plot(fpr, tpr, lw=2, label=f'{name} (AUC={auc_val:.3f})')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.title('各模型ROC对比')
    plt.xlabel('FPR')
    plt.ylabel('TPR')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(f"{save_path}/combined_ROC.png", dpi=300)
    plt.close()

    # DCA
    plt.figure(figsize=(10, 8))
    for name in results:
        plt.plot(thresholds, results[name]['dca'], lw=2, label=name)
    plt.plot(thresholds, np.zeros_like(thresholds), 'k--')
    plt.title('DCA曲线对比')
    plt.xlabel('阈值')
    plt.ylabel('净获益')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(f"{save_path}/combined_DCA.png", dpi=300)
    plt.close()

    # 校准曲线
    plt.figure(figsize=(10, 8))
    for name in results:
        prob_true, prob_pred = results[name]['calibration']
        plt.plot(prob_pred, prob_true, 'o-', label=name)
    plt.plot([0, 1], [0, 1], 'k:')
    plt.title('校准曲线对比')
    plt.xlabel('预测概率')
    plt.ylabel('真实概率')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(f"{save_path}/combined_Cal.png", dpi=300)
    plt.close()


plot_combined()


# =============================
# 指标汇总表
# =============================
eval_df = pd.DataFrame([
    {
        '模型': name,
        'AUC': round(results[name]['roc'][2], 3),
        '准确率': round(results[name]['accuracy'], 3),
        '精确率': round(results[name]['precision'], 3),
        '召回率': round(results[name]['recall'], 3),
        'F1分数': round(results[name]['f1'], 3)
    } for name in results
])
eval_df.to_excel(f"{output_dir}/模型评估结果.xlsx", index=False)
print("\n模型评估结果:")
print(eval_df.to_string(index=False))

# =============================
# 特征重要性
# =============================
tree_models = ['DecisionTree', 'RandomForest', 'XGBoost', 'LightGBM']
fi_df = pd.DataFrame(index=features)

for m in tree_models:
    if m in results and hasattr(results[m]['model'], 'feature_importances_'):
        fi_df[m] = results[m]['model'].feature_importances_

if not fi_df.empty:
    fi_df = fi_df.apply(lambda x: x / x.max(), axis=0)
    fi_df.to_excel(f"{output_dir}/特征重要性.xlsx")

    plt.figure(figsize=(10, 6))
    fi_df.plot(kind='bar')
    plt.title('特征重要性对比')
    plt.tight_layout()
    plt.savefig(f"{output_dir}/特征重要性对比.png", dpi=300)
    plt.close()

print(f"\n✅ 所有结果已保存到: {output_dir}")