"""بوابة جودة للمخرجات: مفيش ملف تالف أو نص-نص بيتبعت.

كل الدوال بترمي RuntimeError برسالة واضحة بالعربي، والبوت بيحوّلها لرد
مفهوم لصاحبه. الرسالة فيها السبب: output_blank / output_tiny / frames_missing /
needs_bigger_card.
"""
import io
import sys


class QualityError(RuntimeError):
    pass


def check_image_bytes(data: bytes, min_side: int = 256) -> tuple:
    """بيرجع (w, h) لو الصورة سليمة، وإلا بيرمي."""
    from PIL import Image, ImageStat
    if not data or len(data) < 200:
        raise QualityError("output_tiny")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except Exception as e:
        raise QualityError("output_unreadable: " + str(e)[:80])
    w, h = img.size
    if min(w, h) < min_side:
        raise QualityError("output_tiny: %dx%d" % (w, h))
    stat = ImageStat.Stat(img.convert("L"))
    if stat.stddev[0] < 1.5:
        raise QualityError("output_blank: تفاصيل قليلة أوي (stddev=%.2f)" % stat.stddev[0])
    if len(data) < 1024:
        raise QualityError("output_tiny: الملف %d بايت" % len(data))
    return (w, h)


def check_frames(frames, min_frames: int = 8) -> int:
    """فيديو ناقص أو فاضي بيترفض قبل ما يتحفظ."""
    if frames is None:
        raise QualityError("frames_missing")
    n = len(frames)
    if n < min_frames:
        raise QualityError("frames_missing: %d من %d" % (n, min_frames))
    return n


def oom_message(model: str, needed_gb: float, have_gb: float) -> str:
    return ("needs_bigger_card: %s محتاج حوالي %.0f جيجا، والكرت المتاح %.0f جيجا. "
            "مش هبعتلك نتيجة ناقصة — يا إما نجرب موديل أخف، يا إما المهمة دي محتاجة كارت أكبر."
            % (model, needed_gb, have_gb))


def guard_oom(fn, model: str, needed_gb: float, have_gb: float = 15.0):
    """بيلف أي تشغيل: لو الذاكرة خلصت بيرمي رسالة واضحة بدل traceback غامض."""
    try:
        return fn()
    except RuntimeError as e:
        msg = str(e).lower()
        if "out of memory" in msg or "cuda error" in msg:
            raise QualityError(oom_message(model, needed_gb, have_gb))
        raise


def selftest() -> int:
    from PIL import Image
    # صورة سليمة
    buf = io.BytesIO()
    img = Image.new("RGB", (512, 512))
    for x in range(0, 512, 8):
        for y in range(512):
            img.putpixel((x, y), (255, 255, 255))
    img.save(buf, format="PNG")
    assert check_image_bytes(buf.getvalue()) == (512, 512)
    # صورة فاضية
    buf2 = io.BytesIO()
    Image.new("RGB", (512, 512), (0, 0, 0)).save(buf2, format="PNG")
    try:
        check_image_bytes(buf2.getvalue())
        raise AssertionError("blank image passed")
    except QualityError as e:
        assert str(e).startswith("output_blank"), str(e)
    # صورة صغيرة
    buf3 = io.BytesIO()
    Image.new("RGB", (64, 64), (255, 255, 255)).save(buf3, format="PNG")
    try:
        check_image_bytes(buf3.getvalue())
        raise AssertionError("tiny image passed")
    except QualityError as e:
        assert str(e).startswith("output_tiny"), str(e)
    # فريمات ناقصة
    try:
        check_frames([1, 2, 3])
        raise AssertionError("short video passed")
    except QualityError as e:
        assert str(e).startswith("frames_missing"), str(e)
    assert check_frames(list(range(14))) == 14
    # رسالة الكارت الصغير
    m = oom_message("svd", 18, 15)
    assert m.startswith("needs_bigger_card"), m
    return 0


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(selftest())
    print("استخدم --selftest")
