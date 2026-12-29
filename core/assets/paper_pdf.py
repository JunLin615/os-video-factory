"""One-based PDF pages, crop boxes in PDF points, annotations in normalized coordinates."""

from functools import lru_cache


@lru_cache(maxsize=16)
def raster(path, page=1, box=None, width=1800):
    import pymupdf
    from PIL import Image

    with pymupdf.open(path) as document:
        if not 1 <= page <= len(document):
            raise ValueError("page out of range")
        source = document[page - 1]
        clip = source.rect if box is None else pymupdf.Rect(box) & source.rect
        if clip.is_empty or width < 1:
            raise ValueError("empty crop")
        scale = width / clip.width
        pix = source.get_pixmap(
            matrix=pymupdf.Matrix(scale, scale), clip=clip, colorspace=pymupdf.csRGB, alpha=False
        )
        return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def highlight(image, region, progress, outline=False):
    from PIL import ImageDraw

    frame = image.copy()
    x, y, r, b = [round(v * image.size[i % 2]) for i, v in enumerate(region)]
    draw = ImageDraw.Draw(frame, "RGBA")
    end = x + round((r - x) * min(1, max(0, progress)))
    if end > x:
        if outline:
            draw.rectangle((x, y, end, b), outline=(228, 32, 75, 245), width=6)
        else:
            draw.rectangle((x, y, end, b), fill=(255, 199, 25, 100))
    return frame
