import os
import json
import difflib
from datetime import datetime

# ----------------------------
# 配置路径
# ----------------------------
OCR_DIR = r"D:/ocr/results"         # 存放 OCR 输出 JSON 的文件夹
GT_DIR = r"D:/ocr/ground_truth"     # 存放人工标注文本（txt）的文件夹
USE_UNIFIED_GT = False              # = True 则只用 1 个统一的 GT 文件
UNIFIED_GT_PATH = r"D:/ocr/gt.txt"  # 统一 Ground Truth 文件（可选）


# ----------------------------
# 工具函数
# ----------------------------
def levenshtein_distance(s1, s2):
    """计算 Levenshtein 编辑距离"""
    len1, len2 = len(s1), len(s2)
    dp = [[0]*(len2+1) for _ in range(len1+1)]

    for i in range(len1+1):
        dp[i][0] = i
    for j in range(len2+1):
        dp[0][j] = j

    for i in range(1, len1+1):
        for j in range(1, len2+1):
            cost = 0 if s1[i-1] == s2[j-1] else 1
            dp[i][j] = min(
                dp[i-1][j] + 1,
                dp[i][j-1] + 1,
                dp[i-1][j-1] + cost
            )
    return dp[len1][len2]


def calc_accuracy(pred_text, gt_text):
    """字符级准确率（difflib）"""
    seq = difflib.SequenceMatcher(None, gt_text, pred_text)
    return seq.ratio()


def calc_edit_distance_accuracy(pred_text, gt_text):
    """编辑距离转准确率"""
    dist = levenshtein_distance(pred_text, gt_text)
    max_len = max(len(gt_text), len(pred_text))
    accuracy = 1 - dist / max_len
    return accuracy, dist


def load_gt(filename):
    """
    优先匹配同名 Ground Truth
    例如：
        OCR:  ocr_20250101_123456.json
        GT:   ocr_20250101_123456.txt
    """
    if USE_UNIFIED_GT:
        return open(UNIFIED_GT_PATH, "r", encoding="utf-8").read()

    base = os.path.splitext(filename)[0]
    gt_path = os.path.join(GT_DIR, base + ".txt")

    if os.path.exists(gt_path):
        return open(gt_path, "r", encoding="utf-8").read()
    else:
        print(f"[警告] 找不到 Ground Truth：{gt_path}")
        return None


def extract_ocr_text(json_path):
    """从 JSON 提取 OCR 文本"""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    page = data["result"][0]
    texts = [item[1][0] for item in page]
    return "\n".join(texts)


# ----------------------------
# 主程序：批量评估
# ----------------------------
def evaluate_batch():
    results = []

    files = [f for f in os.listdir(OCR_DIR) if f.endswith(".json")]
    if not files:
        print("❌ 未找到任何 JSON 文件！")
        return

    print(f"找到 {len(files)} 个 OCR json 文件，开始批量评估...\n")

    for filename in files:
        ocr_path = os.path.join(OCR_DIR, filename)

        # 加载 OCR 文本
        pred_text = extract_ocr_text(ocr_path)

        # 加载 Ground Truth
        gt_text = load_gt(filename)
        if gt_text is None:
            continue

        # 字符级准确率
        acc = calc_accuracy(pred_text, gt_text)

        # 编辑距离 & 准确率
        edit_acc, edit_dist = calc_edit_distance_accuracy(pred_text, gt_text)

        results.append({
            "file": filename,
            "char_accuracy": acc,
            "edit_distance": edit_dist,
            "edit_accuracy": edit_acc,
        })

        print(f"{filename}")
        print(f"  字符级准确率：{acc*100:.2f}%")
        print(f"  编辑距离：{edit_dist}")
        print(f"  编辑距离准确率：{edit_acc*100:.2f}%")
        print("-" * 40)

    # ----------------------------
    # 输出最终汇总
    # ----------------------------
    if results:
        print("\n========== 总结报告 ==========")
        avg_char = sum(r["char_accuracy"] for r in results) / len(results)
        avg_edit = sum(r["edit_accuracy"] for r in results) / len(results)

        print(f"平均字符级准确率：{avg_char*100:.2f}%")
        print(f"平均编辑距离准确率：{avg_edit*100:.2f}%")
        print(f"共评估 {len(results)} 张图片")
        print("==============================")

        # 保存成 CSV
        csv_path = os.path.join(OCR_DIR, "evaluation_summary.csv")
        with open(csv_path, "w", encoding="utf-8") as f:
            f.write("file,char_accuracy,edit_distance,edit_accuracy\n")
            for r in results:
                f.write(f"{r['file']},{r['char_accuracy']},{r['edit_distance']},{r['edit_accuracy']}\n")

        print(f"\n📄 详细报告已输出到：{csv_path}")


if __name__ == "__main__":
    evaluate_batch()
