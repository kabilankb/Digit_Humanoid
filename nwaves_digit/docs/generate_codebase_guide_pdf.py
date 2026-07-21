"""Convert the codebase guide from Markdown to PDF."""
import markdown
from weasyprint import HTML

md_file = "/home/zeux/digit_isaaclab/nwaves_digit/docs/codebase_guide.md"
pdf_file = "/home/zeux/digit_isaaclab/nwaves_digit/docs/codebase_guide.pdf"

with open(md_file, "r") as f:
    md_text = f.read()

html_body = markdown.markdown(md_text, extensions=["tables", "fenced_code", "toc"])

html_full = f"""
<!DOCTYPE html>
<html>
<head>
<style>
    @page {{
        size: A4;
        margin: 2cm 1.8cm;
        @bottom-center {{
            content: counter(page);
            font-size: 10px;
            color: #666;
        }}
    }}
    body {{
        font-family: "Segoe UI", Arial, Helvetica, sans-serif;
        font-size: 11.5px;
        line-height: 1.65;
        max-width: 100%;
        margin: 0;
        padding: 0;
        color: #2c3e50;
    }}
    h1 {{
        color: #1a1a2e;
        border-bottom: 3px solid #e74c3c;
        padding-bottom: 10px;
        font-size: 26px;
        margin-top: 40px;
        page-break-before: auto;
    }}
    h2 {{
        color: #16213e;
        margin-top: 35px;
        font-size: 20px;
        border-bottom: 2px solid #3498db;
        padding-bottom: 6px;
        page-break-before: always;
    }}
    h2:first-of-type {{
        page-break-before: auto;
    }}
    h3 {{
        color: #0f3460;
        font-size: 16px;
        margin-top: 25px;
        border-left: 4px solid #e74c3c;
        padding-left: 10px;
    }}
    h4 {{
        color: #2c3e50;
        font-size: 14px;
        margin-top: 20px;
    }}
    h5 {{
        color: #34495e;
        font-size: 12.5px;
        margin-top: 15px;
    }}
    code {{
        background: #f0f3f7;
        padding: 2px 6px;
        border-radius: 3px;
        font-size: 10.5px;
        font-family: "Consolas", "Monaco", monospace;
        color: #c0392b;
    }}
    pre {{
        background: #f8f9fa;
        padding: 14px 16px;
        border-radius: 6px;
        border-left: 4px solid #3498db;
        overflow-x: auto;
        font-size: 10px;
        line-height: 1.5;
        margin: 12px 0;
    }}
    pre code {{
        background: none;
        padding: 0;
        color: #2c3e50;
    }}
    table {{
        border-collapse: collapse;
        width: 100%;
        margin: 14px 0;
        font-size: 10.5px;
    }}
    th, td {{
        border: 1px solid #ddd;
        padding: 7px 10px;
        text-align: left;
    }}
    th {{
        background: #2c3e50;
        color: white;
        font-weight: 600;
    }}
    tr:nth-child(even) {{
        background: #f8f9fa;
    }}
    hr {{
        border: none;
        border-top: 2px solid #ecf0f1;
        margin: 30px 0;
    }}
    strong {{
        color: #2c3e50;
    }}
    p {{
        margin: 8px 0;
    }}
    ul, ol {{
        margin: 8px 0;
        padding-left: 25px;
    }}
    li {{
        margin: 3px 0;
    }}
    blockquote {{
        border-left: 4px solid #f39c12;
        background: #fef9e7;
        padding: 10px 15px;
        margin: 12px 0;
        font-style: italic;
    }}
    /* Title page styling */
    h1:first-of-type {{
        font-size: 30px;
        text-align: center;
        border-bottom: 4px solid #e74c3c;
        padding-bottom: 15px;
        margin-top: 60px;
        margin-bottom: 5px;
    }}
    h3:first-of-type {{
        text-align: center;
        border-left: none;
        padding-left: 0;
        color: #7f8c8d;
        font-weight: normal;
        font-style: italic;
        font-size: 14px;
        margin-bottom: 30px;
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
