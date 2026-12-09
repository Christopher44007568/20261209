import os
import sys

# Allow `import linearpost` when pytest is launched from the repository root
# or from the tests directory without installing the package.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
