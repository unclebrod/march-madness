"""Main entry point for March Madness modeling and analysis."""

import numpyro
import plotly.io as pio
from dotenv import find_dotenv, load_dotenv

from march_madness.cli import app
from march_madness.log import configure_logging

if __name__ == "__main__":
    load_dotenv(find_dotenv())
    configure_logging()

    numpyro.set_platform("cpu")
    numpyro.set_host_device_count(4)

    pio.renderers.default = "browser"

    app()
