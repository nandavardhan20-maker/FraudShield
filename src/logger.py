import logging
import os
from datetime import datetime

LOG_FILE = f'{datetime.now().strftime("%Y-%m-%d_%H-%M-%S")}.log'

log_dir = os.path.join(os.getcwd(), "logs")      # directory only
os.makedirs(log_dir, exist_ok=True)              # create the directory

LOG_FILE_PATH = os.path.join(log_dir, LOG_FILE)  # full file path

logging.basicConfig(
    filename=LOG_FILE_PATH,
    format="[%(asctime)s] %(lineno)d %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)