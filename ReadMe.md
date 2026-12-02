Primer commit del readme 
## PDF collection:
https://drive.google.com/drive/folders/13KcSqSuaESaaI1xyOzKc9n-eVwAKHC6H?usp=drive_link

## Dependencies
### 1. Create a virtual environment (optional but highly recommended)
python -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate

### 2. Install everything at once
pip install -r requirements.txt

# Project Setup
1. install dependencies
2. Download PDFs from Drive and place them in data/raw_pdfs/ inside the correct folders.
3. Run python extract.py
4. Run python chunk.py
5. Run python index.py
6. Run python chatbot_prueba.py