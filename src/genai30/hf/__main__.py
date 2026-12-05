"""``python -m genai30.hf sentiment|ner|qa ...``"""

import sys

from .pipelines import main

sys.exit(main())
