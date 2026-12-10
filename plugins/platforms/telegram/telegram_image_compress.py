"""Large-image pre-compression for Telegram photo uploads (moved out of ``adapter.py``)."""
from __future__ import annotations

import logging
import os
from typing import Optional

logger = logging.getLogger("plugins.platforms.telegram.adapter")


class TelegramImageCompressMixin:
    # Large-image compression for Telegram photo sends. Behind an HTTP proxy the PTB
    # media_write_timeout is easily exceeded by raw PNGs > 1-2MB; pre-compressing to
    # progressive JPEG keeps the upload well under the timeout and reduces bandwidth.
    _IMG_JPEG_QUALITY = 85
    _IMG_MAX_DIMENSION = 1600  # above this, resize before JPEG
    _IMG_COMPRESS_THRESHOLD_BYTES = 1_048_576  # 1MB

    @staticmethod
    def _sniff_raster_format(image_path: str) -> Optional[str]:
        """Identify convertible raster formats by magic bytes.

        Replacement for stdlib ``imghdr`` (removed in Python 3.13). Returns
        one of ``png``/``gif``/``webp``/``bmp``/``tiff`` or None.
        """
        try:
            with open(image_path, "rb") as fh:
                head = fh.read(16)
        except OSError:
            return None
        if head.startswith(b"\x89PNG\r\n\x1a\n"):
            return "png"
        if head.startswith((b"GIF87a", b"GIF89a")):
            # GIFs are excluded: converting flattens animations to one frame.
            return None
        if head.startswith(b"RIFF") and head[8:12] == b"WEBP":
            return "webp"
        if head.startswith(b"BM"):
            return "bmp"
        if head.startswith((b"II*\x00", b"MM\x00*")):
            return "tiff"
        return None

    def _compress_image_to_jpeg(self, image_path: str) -> Optional[str]:
        """Pre-compress a large image to progressive JPEG before upload.

        Behind an HTTP proxy (e.g. tgapi.indevs.in) the PTB
        media_write_timeout (~20s) is easily exceeded by raw PNGs > 1-2MB.
        A progressive JPEG at ~85% quality keeps the upload well under the
        timeout while remaining visually equivalent for photos / info-graphics.

        Returns the path to a temporary JPEG, or None when the original can be
        used as-is (already small / already JPEG / Pillow not available). The
        caller is responsible for cleaning up the returned temp file.
        """
        import tempfile

        try:
            file_size = os.path.getsize(image_path)
        except OSError:
            return None

        ext = os.path.splitext(image_path)[1].lower()

        # Already JPEG — no gain in converting back
        if ext in (".jpg", ".jpeg"):
            return None

        # Skip tiny files; conversion cost > upload benefit
        if file_size < self._IMG_COMPRESS_THRESHOLD_BYTES:
            return None

        # Only convert raster image formats (png, gif, webp, bmp, tiff).
        # Magic-byte sniff instead of the stdlib imghdr module, which was
        # removed in Python 3.13.
        if self._sniff_raster_format(image_path) is None:
            return None

        try:
            from PIL import Image
        except Exception:
            # Pillow missing: fall back to uploading the original (may timeout)
            logger.warning("[%s] Pillow not available for image compression", self.name)
            return None

        try:
            # Close the source handle before returning: convert()/resize() produce new images, so
            # the original file object would otherwise stay open until garbage collection.
            with Image.open(image_path) as src:
                if src.mode in ("RGBA", "LA", "P"):
                    # Alpha-capable modes: composite onto a white background so
                    # transparency doesn't render as black in the JPEG.
                    background = Image.new("RGB", src.size, (255, 255, 255))
                    layer = src.convert("RGBA") if src.mode == "P" else src
                    if layer.mode in ("RGBA", "LA"):
                        background.paste(layer, mask=layer.split()[-1])
                    else:
                        background.paste(layer)
                    img = background
                else:
                    img = src.convert("RGB")

            max_w, max_h = img.size
            max_dim = max(max_w, max_h)
            if max_dim > self._IMG_MAX_DIMENSION:
                scale = self._IMG_MAX_DIMENSION / max_dim
                img = img.resize((int(max_w * scale), int(max_h * scale)), Image.LANCZOS)

            fd, tmp = tempfile.mkstemp(
                suffix=".jpg",
                prefix="tg_compress_",
            )
            os.close(fd)

            img.save(
                tmp,
                "JPEG",
                quality=self._IMG_JPEG_QUALITY,
                progressive=True,
                optimize=True,
            )
            logger.info(
                "[%s] Pre-compressed %s (%.1fKB → %s %.1fKB) for Telegram upload",
                self.name,
                image_path,
                file_size / 1024,
                tmp,
                os.path.getsize(tmp) / 1024,
            )
            return tmp
        except Exception as e:
            logger.warning(
                "[%s] Image compression failed, uploading original: %s",
                self.name,
                e,
            )
            return None
