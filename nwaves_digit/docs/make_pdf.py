"""Convert the VR transformation doc from Markdown to PDF."""
import markdown
from weasyprint import HTML

md_file = "/home/zeux/digit_isaaclab/nwaves_digit/docs/vr_transformation_explained.md"
pdf_file = "/home/zeux/digit_isaaclab/nwaves_digit/docs/vr_transformation_explained.pdf"

with open(md_file, "r") as f:
    md_text = f.read()

html_body = markdown.markdown(md_text, extensions=["tables", "fenced_code"])

html_full = f"""
<!DOCTYPE html>
<html>
<head>
<style>
    body {{
        font-family: Arial, Helvetica, sans-serif;
        font-size: 13px;
        line-height: 1.6;
        max-width: 750px;
        margin: 40px auto;
        padding: 0 20px;
        color: #333;
    }}
    h1 {{
        color: #1a1a2e;
        border-bottom: 2px solid #1a1a2e;
        padding-bottom: 8px;
        font-size: 24px;
    }}
    h2 {{
        color: #16213e;
        margin-top: 30px;
        font-size: 18px;
    }}
    h3 {{
        color: #0f3460;
        font-size: 15px;
    }}
    code {{
        background: #f4f4f4;
        padding: 2px 5px;
        border-radius: 3px;
        font-size: 12px;
    }}
    pre {{
        background: #f4f4f4;
        padding: 12px;
        border-radius: 5px;
        border-left: 3px solid #0f3460;
        overflow-x: auto;
        font-size: 11px;
        line-height: 1.4;
    }}
    pre code {{
        background: none;
        padding: 0;
    }}
    table {{
        border-collapse: collapse;
        width: 100%;
        margin: 15px 0;
    }}
    th, td {{
        border: 1px solid #ddd;
        padding: 8px;
        text-align: left;
        font-size: 12px;
    }}
    th {{
        background: #16213e;
        color: white;
    }}
    tr:nth-child(even) {{
        background: #f9f9f9;
    }}
    hr {{
        border: none;
        border-top: 1px solid #ddd;
        margin: 25px 0;
    }}
    strong {{
        color: #0f3460;
    }}
</style>
</head>
<body>
{html_body}
</body>
</html>
"""

HTML(string=html_full).write_pdf(pdf_file)
print(f"PDF saved to: {pdf_file}")
