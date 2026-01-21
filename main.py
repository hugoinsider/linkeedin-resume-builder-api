import os
import json
import asyncio
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from playwright.async_api import async_playwright
from openai import OpenAI
from dotenv import load_dotenv

# Carrega as variáveis do arquivo .env
load_dotenv()

# Inicializa o cliente OpenAI (versão atualizada 1.0+)
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

app = FastAPI(title="Resume AI Backend", version="1.0.0")

# Configuração de CORS para permitir que o React (Vite) acesse a API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # Em produção, substitua pelo domínio do seu site
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

async def scrape_linkedin(url: str):
    """Realiza o scraping do perfil de forma assíncrona e segura com rolagem profunda."""
    async with async_playwright() as p:
        # Launch browser com flags para evitar detecção
        browser = await p.chromium.launch(headless=True)
        
        try:
            context = await browser.new_context(
                user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
                viewport={'width': 1280, 'height': 1000}
            )

            # Injeção do Cookie de Sessão
            await context.add_cookies([{
                'name': 'li_at',
                'value': os.getenv("LINKEEDIN_LI_AT"),
                'domain': '.www.linkedin.com',
                'path': '/',
            }])
            
            page = await context.new_page()
            
            # Aumentamos o timeout para 60s pois o LinkedIn pode ser lento
            await page.goto(url, wait_until="domcontentloaded", timeout=60000)

            # --- ROLAGEM GRADUAL (Essencial para carregar todas as seções) ---
            # Rola 3 vezes devagar para garantir que "Experiência" e "Educação" apareçam
            for _ in range(3):
                await page.mouse.wheel(0, 1000)
                await asyncio.sleep(1) 

            # Espera carregar o conteúdo principal
            try:
                await page.wait_for_selector('main', timeout=10000)
                # Extrai o texto do main (onde estão as experiências e competências) [cite: 7, 16]
                content = await page.evaluate("() => document.querySelector('main').innerText")
            except:
                # Backup: Se o seletor 'main' falhar, pega o corpo todo
                content = await page.evaluate("() => document.body.innerText")

            return content

        except Exception as e:
            print(f"Erro crítico no Scraping: {e}")
            return None
        finally:
            # Garante que o navegador fecha sempre, evitando travar sua RAM
            await browser.close()

@app.post("/generate-json")
async def generate_resume_json(linkedin_url: str = Query(..., description="URL do perfil do LinkedIn")):
    if not linkedin_url:
        raise HTTPException(status_code=400, detail="A URL do LinkedIn é obrigatória.")

    # 1. Executa o Scraping
    raw_text = await scrape_linkedin(linkedin_url)
    
    if not raw_text or len(raw_text) < 300:
        raise HTTPException(
            status_code=500, 
            detail="Não foi possível extrair dados do perfil. O LinkedIn pode ter bloqueado o acesso ou o perfil é privado."
        )

    # print("Texto bruto extraído do LinkedIn:")
    # print(raw_text)  # Imprime os primeiros 1000 caracteres para

    json_structure = {
        "profile": {
            "name": "", "headline": "", "location": "", "summary": "",
            "contact": {"linkedin": "", "email": "", "website": "", "phone": ""}
        },
        "experience": [{
            "company": "", "role": "", "period": "", "location": "",
            "description": "", "achievements": []
        }],
        "education": [{"institution": "", "degree": "", "period": "", "status": ""}],
        "skills": {"technical": [], "soft_skills": [], "tools": []},
        "languages": [{"language": "", "level": ""}],
        "certifications": [{"name": "", "year": ""}],
        "projects": [{"name": "", "description": ""}]
    }

    try:
        system_content = f"""
        És um extrator de dados de alta precisão. 
        REGRAS CRÍTICAS:
        1. Extrai APENAS informações que estejam explicitamente no texto fornecido.
        2. Se uma informação (como email ou telefone) NÃO estiver no texto, deixa o campo vazio (""). 
        3. NÃO inventes datas, empresas ou competências.
        4. Mantém a estrutura fiel a este JSON: {json.dumps(json_structure)}
        """
        # O modelo gpt-4o-mini é o mais barato e excelente para JSON
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_content},
                {"role": "user", "content": f"Aqui está o perfil do LinkedIn: {linkedin_url}. Texto bruto extraído: {raw_text}"}
            ],
            response_format={ "type": "json_object" },
            max_tokens=2000 # Limita o gasto de saída
        )

        return json.loads(response.choices[0].message.content)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erro na IA: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", 8000)))