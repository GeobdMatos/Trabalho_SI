## Executando o projeto em outra máquina com Docker

A aplicação está disponível no Docker Hub, permitindo sua execução em outras máquinas sem a necessidade de instalar manualmente o Python, as bibliotecas do projeto ou o Tesseract OCR.

### 1. Pré-requisitos

- Docker instalado e em execução.
- Conexão com a internet.

Documentação de instalação: https://docs.docker.com/engine/install/

### 2. Baixar a imagem Docker

Abra o terminal e execute:

```bash
docker pull geobdmatos/trabalho-si-api:1.0
```

Esse comando baixa a imagem da API diretamente do Docker Hub.

### 3. Executar a aplicação

Execute o seguinte comando:

```bash
docker run -d \
  -p 8000:8000 \
  --name trabalho-si-api \
  --restart unless-stopped \
  geobdmatos/trabalho-si-api:1.0
```

A aplicação será iniciada em segundo plano, disponibilizando a API na porta 8000.

### 4. Acessar a API

Após iniciar o contêiner, acesse pelo navegador:

- **API:** http://localhost:8000
- **Documentação interativa (Swagger):** http://localhost:8000/docs

Na documentação Swagger, é possível testar o endpoint `POST /predict`, responsável pela classificação de documentos.

### 5. Verificar o contêiner

Para verificar se a aplicação está em execução:

```bash
docker ps
```

Para visualizar os registros da aplicação:

```bash
docker logs trabalho-si-api
```

### 6. Parar e remover a aplicação

Para parar o contêiner:

```bash
docker stop trabalho-si-api
```

Para removê-lo:

```bash
docker rm trabalho-si-api
```

### 7. Atualizar a imagem

Caso uma nova versão seja publicada no Docker Hub, execute:

```bash
docker pull geobdmatos/trabalho-si-api:1.0
docker stop trabalho-si-api
docker rm trabalho-si-api
```

Em seguida, execute novamente o comando da etapa 3 para iniciar a nova versão.

---

**Imagem Docker:** https://hub.docker.com/r/geobdmatos/trabalho-si-api

**Repositório do projeto:** https://github.com/GeobdMatos/Trabalho_SI
