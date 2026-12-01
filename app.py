from __future__ import annotations

from yolo_app.app import CUSTOM_CSS, build_theme, create_app

demo = create_app()

if __name__ == "__main__":
    demo.launch(
        theme=build_theme(),
        css=CUSTOM_CSS,
    )
