"""Force every test offline: no database, no messages, no real model files.

Runs before any project module is imported. load_dotenv() never overrides a
variable that already exists, so blanking them here beats the real .env.
"""

import os
import tempfile

for _name in (
    "SUPABASE_URL", "SUPABASE_SERVICE_KEY", "SUPABASE_KEY",
    "TWILIO_ACCOUNT_SID", "TWILIO_AUTH_TOKEN", "ALERT_WHATSAPP_TO",
    "SENDGRID_API_KEY", "ALERT_EMAIL_TO", "ADMIN_API_KEY", "ALLOWED_ORIGINS",
):
    os.environ[_name] = ""

os.environ["MODEL_DIR"] = tempfile.mkdtemp(prefix="pwr_test_models_")
os.environ["ENABLE_SCHEDULER"] = "false"
os.environ["ALLOWED_ORIGINS"] = "http://localhost:5173"
