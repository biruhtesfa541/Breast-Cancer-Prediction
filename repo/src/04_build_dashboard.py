"""Build dashboard/dashboard.html from template.html and dashboard_data.json."""
from pathlib import Path

folder = Path(__file__).resolve().parent.parent / "dashboard"
template = (folder / "template.html").read_text(encoding="utf-8")
data = (folder / "dashboard_data.json").read_text(encoding="utf-8").strip()
page = template.replace("/*DATA*/", data.replace("</", "<\\/"))

# A full HTML skeleton: without </body>, Live Server injects its script inside the JavaScript.
if "<!doctype" not in page[:200].lower():
    page = ('<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
            '</head>\n<body>\n' + page + '\n</body>\n</html>\n')

(folder / "dashboard.html").write_text(page, encoding="utf-8")
print("Built", folder / "dashboard.html")
