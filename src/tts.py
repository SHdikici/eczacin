"""Türkçe sesli bilgilendirme (TTS) modülü.

Birincil motor: edge-tts (doğal Türkçe nöral ses)
Yedek motor: gTTS (edge-tts bağlantı sorunu yaşarsa otomatik devreye girer)
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Tuple


DEFAULT_VOICE = "tr-TR-EmelNeural"  # Alternatif: "tr-TR-AhmetNeural"


async def _edge_tts_save(text: str, output_path: Path, voice: str) -> None:
    import edge_tts

    communicate = edge_tts.Communicate(text=text, voice=voice)
    await communicate.save(str(output_path))


def synthesize_speech(
    text: str,
    output_path: str | Path = "outputs/audio/sonuc.mp3",
    voice: str = DEFAULT_VOICE,
    allow_gtts_fallback: bool = True,
) -> Tuple[str, str]:
    """Metni MP3 ses dosyasına dönüştürür.

    Returns:
        (dosya_yolu, kullanilan_motor)
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    clean_text = text.strip() or "İlaç bilgisi okunamadı. Lütfen fotoğrafı tekrar çekiniz."

    try:
        try:
            asyncio.get_running_loop()
            # Jupyter/Colab içinde zaten çalışan bir event loop varsa yeni thread'de çalıştır
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                pool.submit(
                    lambda: asyncio.run(_edge_tts_save(clean_text, out, voice))
                ).result()
        except RuntimeError:
            asyncio.run(_edge_tts_save(clean_text, out, voice))
        return str(out), "edge-tts"
    except Exception:
        if not allow_gtts_fallback:
            raise
        from gtts import gTTS

        tts = gTTS(text=clean_text, lang="tr")
        tts.save(str(out))
        return str(out), "gTTS"
