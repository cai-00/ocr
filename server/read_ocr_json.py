import json
import difflib

def load_ocr_text(json_path):
    """从 OCR JSON 读取所有识别文本，按顺序拼成一个大字符串"""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if "result" not in data:
        raise ValueError("JSON 文件中缺少 'result' 字段")

    page = data["result"][0]
    
    all_text = []
    for item in page:
        txt = item[1][0]  # OCR 文本
        all_text.append(txt)

    return "\n".join(all_text)


def load_ground_truth(gt_path):
    """读取人工标注的真实文本"""
    with open(gt_path, "r", encoding="utf-8") as f:
        return f.read()


# ----------------------------
# 字符级准确率（difflib）
# ----------------------------
def calc_accuracy(pred_text, gt_text):
    """使用 difflib 计算字符级准确率"""
    seq = difflib.SequenceMatcher(None, gt_text, pred_text)
    return seq.ratio()


# ----------------------------
# 编辑距离（Levenshtein Distance）
# ----------------------------
def levenshtein_distance(s1, s2):
    """纯 Python 实现 Levenshtein 编辑距离"""
    len1, len2 = len(s1), len(s2)

    # 初始化 DP 表
    dp = [[0] * (len2 + 1) for _ in range(len1 + 1)]

    for i in range(len1 + 1):
        dp[i][0] = i
    for j in range(len2 + 1):
        dp[0][j] = j

    # DP 计算
    for i in range(1, len1 + 1):
        for j in range(1, len2 + 1):
            cost = 0 if s1[i - 1] == s2[j - 1] else 1

            dp[i][j] = min(
                dp[i - 1][j] + 1,     # 删除
                dp[i][j - 1] + 1,     # 插入
                dp[i - 1][j - 1] + cost  # 替换
            )
    return dp[len1][len2]


def calc_edit_distance_accuracy(pred_text, gt_text):
    """编辑距离转换成准确率"""
    dist = levenshtein_distance(pred_text, gt_text)
    max_len = max(len(gt_text), len(pred_text))
    accuracy = 1 - dist / max_len
    return accuracy, dist


# ----------------------------
# 主程序
# ----------------------------
if __name__ == "__main__":
    # 修改成你的 JSON & ground truth 路径
    json_path = r"D:\ocr\results\ocr_20251123_161952.json"
    gt_path = r"D:\ocr\ground_truth\ground_truth.txt"

    print("读取 OCR JSON...")
    pred_text = load_ocr_text(json_path)

    print("\n=== OCR 输出文本 ===")
    print(pred_text)

    print("\n读取人工标注文本...")
    gt_text = load_ground_truth(gt_path)

    print("\n=== Ground Truth ===")
    print(gt_text)

    # 字符级准确率
    char_acc = calc_accuracy(pred_text, gt_text)

    # 编辑距离准确率
    edit_acc, edit_dist = calc_edit_distance_accuracy(pred_text, gt_text)

    print("\n==============================")
    print(f"字符级准确率（difflib）：{char_acc * 100:.2f}%")
    print(f"编辑距离（Levenshtein）：{edit_dist}")
    print(f"编辑距离准确率：{edit_acc * 100:.2f}%")
    print("==============================")
