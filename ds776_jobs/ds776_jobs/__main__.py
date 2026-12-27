import sys
from . import doctor

sys.exit(0 if doctor() else 1)
