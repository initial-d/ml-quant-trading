"""Render the bilingual social cards for the four-day mask-first example.

Requires Pillow: python3 -m pip install Pillow
"""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs" / "assets"
LATIN = "/System/Library/Fonts/Avenir Next.ttc"
CJK = "/System/Library/Fonts/Hiragino Sans GB.ttc"
SIZE = (1200, 630)


def font(size: int, language: str) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(CJK if language == "zh" else LATIN, size)


def render(language: str) -> None:
    chinese = language == "zh"
    copy = (
        {
            "title": "先屏蔽输入，再计算滚动因子",
            "subtitle": "四天收盘价 · 第 4 天的三日滚动均值",
            "left": "先计算，只排除第 3 天输出",
            "right": "先排除第 3 天输入",
            "left_note": "第 3 天的 110 仍进入后续窗口",
            "right_note": "窗口只使用两个有效观测",
            "footer": "示意性因子输入规则 · 不代表策略收益",
        }
        if chinese
        else {
            "title": "Why mask before rolling?",
            "subtitle": "Four observed closes · day 4 rolling mean",
            "left": "Compute, then exclude day 3 output",
            "right": "Exclude day 3 input, then compute",
            "left_note": "Day 3's 110 still enters the next window",
            "right_note": "The window uses two valid observations",
            "footer": "Illustrative factor-input rule · no performance claim",
        }
    )
    image = Image.new("RGB", SIZE, "#f5faf8")
    draw = ImageDraw.Draw(image)
    dark, muted, green = "#172e34", "#52666a", "#08745f"
    draw.rounded_rectangle((40, 34, 1160, 596), radius=30, fill="white")
    draw.text((70, 59), "MLQUANT  /  WORKED EXAMPLE", font=font(19, "en"), fill=green)
    draw.text((70, 101), copy["title"], font=font(48 if chinese else 52, language), fill=dark)
    draw.text((71, 171), copy["subtitle"], font=font(23, language), fill=muted)

    for x, fill, border in ((70, "#fff7ea", "#dfb875"), (613, "#e9f5f0", "#65ad97")):
        draw.rounded_rectangle(
            (x, 235, x + 517, 479), radius=20, fill=fill, outline=border, width=2
        )
    draw.text((94, 259), copy["left"], font=font(25 if chinese else 23, language), fill=dark)
    draw.text((637, 259), copy["right"], font=font(25 if chinese else 23, language), fill=dark)
    draw.text((94, 326), "(100 + 110 + 102) / 3", font=font(29, "en"), fill=dark)
    draw.text((637, 326), "(100 + 102) / 2", font=font(30, "en"), fill=dark)
    draw.text((94, 374), "= 104", font=font(54, "en"), fill="#975a12")
    draw.text((637, 374), "= 101", font=font(54, "en"), fill=green)
    draw.text((94, 438), copy["left_note"], font=font(18, language), fill=muted)
    draw.text((637, 438), copy["right_note"], font=font(18, language), fill=muted)

    draw.text((70, 520), copy["footer"], font=font(20, language), fill=muted)
    draw.text((70, 553), "initial-d.github.io/ml-quant-trading", font=font(17, "en"), fill=green)
    suffix = ".zh-CN" if chinese else ""
    image.save(ASSETS / f"mask-first-preview{suffix}.png", optimize=True)


if __name__ == "__main__":
    render("en")
    render("zh")
