from dotenv import load_dotenv

from app.observability.logging import configure_logging
from app.observability.tracing import configure_tracing


load_dotenv()
configure_logging()
configure_tracing()
