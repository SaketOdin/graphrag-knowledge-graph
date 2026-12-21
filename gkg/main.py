"""ASGI entry point: ``uvicorn gkg.main:app``."""

from gkg.api import create_app
from gkg.config import get_settings

app = create_app(get_settings())
