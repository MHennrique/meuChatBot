import datetime
import json
import operator
import re
import spacy
import requests
from bs4 import BeautifulSoup
from googlesearch import search
import urllib3

# --- 1. CONFIGURAÇÃO INICIAL E BIBLIOTECAS ---
# Desabilita avisos de segurança para conexões HTTPS não verificadas
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

try:
    # Carrega o modelo de linguagem do spaCy. 'md' é melhor para similaridade.
    nlp = spacy.load("pt_core_news_md")
except OSError:
    print("ERRO: Modelo 'pt_core_news_md' não encontrado.")
    print("Por favor, execute no seu terminal: python -m spacy download pt_core_news_md")
    exit()

NOME_ARQUIVO_MEMORIA = "conhecimento01.json"

# --- 2. MÓDULO DE GERENCIAMENTO DE MEMÓRIA (JSON) ---
def carregar_memoria():
    """Carrega o conhecimento salvo do arquivo JSON."""
    try:
        with open(NOME_ARQUIVO_MEMORIA, 'r', encoding='utf-8') as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}

def salvar_memoria(memoria):
    """Salva o conhecimento no arquivo JSON."""
    with open(NOME_ARQUIVO_MEMORIA, 'w', encoding='utf-8') as f:
        json.dump(memoria, f, indent=4, ensure_ascii=False)

# --- 3. MÓDULO DE HABILIDADES (FERRAMENTAS DO CHATBOT) ---

def buscar_resposta_similar(doc_usuario, memoria, limiar=0.92):
    """
    Usa similaridade para encontrar uma pergunta parecida, mas agora verifica
    se o assunto principal (entidades ou substantivos) é o mesmo.
    """
    if not memoria: return None

    assuntos_usuario = {chunk.root.text.lower() for chunk in doc_usuario.noun_chunks}
    if not assuntos_usuario:
        assuntos_usuario = {token.text.lower() for token in doc_usuario if token.pos_ == 'NOUN'}

    for pergunta_salva, resposta in memoria.items():
        doc_salvo = nlp(pergunta_salva)
        if doc_salvo.vector_norm and doc_usuario.vector_norm:
            similaridade = doc_usuario.similarity(doc_salvo)
            if similaridade >= limiar:
                assuntos_salvos = {chunk.root.text.lower() for chunk in doc_salvo.noun_chunks}
                if not assuntos_salvos:
                    assuntos_salvos = {token.text.lower() for token in doc_salvo if token.pos_ == 'NOUN'}
                if assuntos_usuario == assuntos_salvos:
                    return resposta
    return None

def habilidade_calculadora(texto):
    """Detecta e resolve expressões matemáticas simples."""
    ops = {'+': operator.add, '-': operator.sub, '*': operator.mul, '/': operator.truediv}
    match = re.search(r'(\d+(?:\.\d+)?)\s*([+\-*/])\s*(\d+(?:\.\d+)?)', texto)
    if match:
        num1, op, num2 = match.groups()
        num1, num2 = float(num1), float(num2)
        if op == '/' and num2 == 0: return "Não é possível dividir por zero."
        resultado = ops[op](num1, num2)
        return f"O resultado é {int(resultado) if resultado == int(resultado) else round(resultado, 2)}."
    return None

def habilidade_data_hora(texto):
    """Fornece a data, hora ou dia da semana."""
    doc = nlp(texto.lower())
    lemmas = {token.lemma_ for token in doc}
    if 'dia' in lemmas and 'semana' in lemmas:
        dias = ["segunda-feira", "terça-feira", "quarta-feira", "quinta-feira", "sexta-feira", "sábado", "domingo"]
        hoje = datetime.datetime.now()
        return f"Hoje é {dias[hoje.weekday()]}."
    if 'hora' in lemmas:
        return f"Agora são {datetime.datetime.now().strftime('%H:%M')}."
    if 'data' in lemmas or 'dia' in lemmas:
        return f"Hoje é {datetime.datetime.now().strftime('%d/%m/%Y')}."
    return None

def limpar_texto(texto):
    """Remove artefatos comuns de web scraping como marcadores de citação."""
    texto = re.sub(r'\[\s*(\d+|[a-zA-Z])\s*\]', '', texto) # Remove [1], [a], etc.
    return texto.strip()

def habilidade_pesquisa_web(query):
    """
    Pesquisa na web de forma mais inteligente, priorizando o tipo de informação
    solicitada na pergunta (tradução, data, clima, etc.).
    """
    print(f"(Pesquisando na web por: '{query}')")
    try:
        urls = list(search(query, num_results=5, lang="pt"))
        if not urls: return None
        
        query_lower = query.lower()
        palavras_chave_query = {token.lemma_.lower() for token in nlp(query_lower) if not token.is_stop and not token.is_punct}

        for url in urls:
            if not url.startswith('http'): continue
            
            try:
                response = requests.get(url, headers={'User-Agent': 'Mozilla/5.0'}, verify=False, timeout=10)
                response.raise_for_status()
                soup = BeautifulSoup(response.text, 'html.parser')
                
                for element in soup(["script", "style", "nav", "footer", "header", "aside"]):
                    element.decompose()

                texto_completo = " ".join(p.get_text(" ", strip=True) for p in soup.find_all(['p', 'h1', 'h2', 'li']))
                if not texto_completo: continue

                doc = nlp(texto_completo)
                
                melhor_sentenca = ""
                maior_pontuacao = 0

                for sent in doc.sents:
                    texto_sentenca = sent.text.strip()
                    if len(texto_sentenca.split()) < 4 or len(texto_sentenca.split()) > 80:
                        continue
                    
                    pontuacao_atual = 0
                    lemmas_sentenca = {token.lemma_.lower() for token in sent if not token.is_stop and not token.is_punct}
                    
                    pontuacao_atual += len(palavras_chave_query.intersection(lemmas_sentenca))

                    # Bônus para tipos de perguntas específicas
                    if any(w in query_lower for w in ['quando', 'ano', 'data']):
                        if re.search(r'\b(19\d{2}|20\d{2})\b', texto_sentenca): pontuacao_atual += 5
                    
                    if any(w in query_lower for w in ['como falar', 'como se diz', 'em inglês', 'tradução']):
                         if len(lemmas_sentenca) < 10: pontuacao_atual += 5

                    if any(w in query_lower for w in ['previsão', 'tempo', 'clima']):
                        if any(k in texto_sentenca.lower() for k in ['°c', 'temperatura', 'sol', 'chuva', 'máxima', 'mínima']): pontuacao_atual += 5

                    if pontuacao_atual > maior_pontuacao:
                        maior_pontuacao = pontuacao_atual
                        melhor_sentenca = texto_sentenca
                
                if melhor_sentenca:
                    return limpar_texto(melhor_sentenca)

            except requests.exceptions.RequestException:
                continue

        return "Encontrei fontes, mas não consegui extrair uma resposta específica."

    except Exception:
        return None

# --- 4. MÓDULO DE ORQUESTRAÇÃO E CONTEXTO ---

def gerenciar_contexto(entrada_atual, doc_atual, contexto):
    """Analisa a entrada para manter, usar ou limpar o contexto da conversa."""
    gatilhos_mudanca = ['mudar de assunto', 'outro assunto', 'esqueça']
    if any(g in entrada_atual.lower() for g in gatilhos_mudanca):
        contexto['ultimo_assunto'] = None
        return entrada_atual, contexto, "Certo! Sobre o que quer falar agora?"
    
    nova_entidade_encontrada = None
    if doc_atual.ents:
        for ent in doc_atual.ents:
            if ent.label_ in ['PERSON', 'ORG', 'LOC']:
                nova_entidade_encontrada = ent.text
                break
    
    if nova_entidade_encontrada:
        contexto['ultimo_assunto'] = nova_entidade_encontrada
        return entrada_atual, contexto, None

    pronomes = {'ele', 'ela', 'dele', 'dela', 'onde'}
    tokens = {token.text.lower() for token in doc_atual}
    if (len(tokens) < 5 or pronomes.intersection(tokens)) and contexto.get('ultimo_assunto'):
        entrada_com_contexto = f"{entrada_atual} {contexto['ultimo_assunto']}"
        return entrada_com_contexto, contexto, None

    return entrada_atual, contexto, None

def processar_entrada(entrada, memoria, contexto):
    """
    Função principal que orquestra a resposta do chatbot.
    """
    doc_entrada = nlp(entrada)
    
    entrada_processada, contexto, msg_contexto = gerenciar_contexto(entrada, doc_entrada, contexto)
    if msg_contexto:
        return msg_contexto, memoria, contexto
    
    doc_processado = nlp(entrada_processada)
    
    resposta = buscar_resposta_similar(doc_processado, memoria)
    if resposta:
        return resposta, memoria, contexto
        
    resposta = habilidade_data_hora(entrada_processada)
    if resposta: return resposta, memoria, contexto
    
    resposta = habilidade_calculadora(entrada_processada)
    if resposta: return resposta, memoria, contexto

    resposta = habilidade_pesquisa_web(entrada_processada)
    if resposta:
        memoria[entrada_processada] = resposta
        salvar_memoria(memoria)
        return resposta, memoria, contexto
        
    return "Desculpe, não consegui entender ou encontrar uma resposta para isso.", memoria, contexto

# --- 5. LOOP PRINCIPAL DE EXECUÇÃO ---
if __name__ == "__main__":
    memoria_chatbot = carregar_memoria()
    contexto_conversa = {'ultimo_assunto': None}
    
    print("Chatbot Vivendo e Aprendendo v1.4 Olá como posso te ajudar?")

    while True:
        entrada_usuario = input("Você: ")
        if entrada_usuario.lower().strip() == 'sair':
            print("Chatbot: Até a próxima!")
            break
        
        resposta_final, memoria_chatbot, contexto_conversa = processar_entrada(entrada_usuario, memoria_chatbot, contexto_conversa)
        
        print(f"Chatbot: {resposta_final}")

