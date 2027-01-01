# BLOCKER: Catalog (.cat) Generation

**Data:** 2027-01-01  
**Fase:** 46  
**Estado:** BLOQUEADO — requer intervencao externa

---

## Problema

O INF referencia `CatalogFile = umc_monitor.cat`, mas o ficheiro .cat
nao foi gerado e nao pode ser gerado com as ferramentas disponiveis nesta maquina.

---

## Ferramentas tentadas

### inf2cat.exe
**Estado:** NAO INSTALADO em qualquer local da maquina.  
Confirmado por agente de background: `inf2cat.exe` ausente em
`C:\Program Files (x86)\Windows Kits\10\bin\*\x64\` e em qualquer outro path.

**Solucao:** Instalar Windows SDK (componente "Windows Driver Kit" ou "Catalog
Tools") via Visual Studio Installer, ou copiar de outra maquina com WDK instalado.

---

### makecat.exe (Windows Kits 10.0.28000.0)
**Estado:** Presente, mas falha com `ERROR_INVALID_PARAMETER`.

**Comando tentado:**
```powershell
makecat.exe C:\Users\luisf\driver-umc\kernel\umc_monitor\x64\Release\umc_monitor_cdf.txt
```

**Erro:**
```
Failed: CryptCATCDFOpen. Last Error: 0x00000057
ERROR_INVALID_PARAMETER
```

**Causa conhecida:** O formato CDF (Catalog Definition File) requer a
estrutura correcta para o Windows Catalog API. O ficheiro CDF criado
(`umc_monitor_cdf.txt`) tem a secção `[CatalogHeader]` e `[CatalogFiles]`,
mas o Windows Catalog API rejeita a sintaxe usada.

**Tentativas adicionais:**
- `makecat /c output.cat cdf.txt` — flag `/c` nao existe (exit 1).
- Procurar exemplos de CDF na maquina — nenhum encontrado.
- Verificar strings no binario makecat.exe — apenas "CATATTR" encontrado,
  sem "CatalogHeader" ou "CatalogFiles".

**Conclusao:** makecat.exe nesta versao do Windows SDK nao aceita o formato
CDF usado, ou requer uma sintaxe diferente nao documentada publicamente
acessivel nesta maquina.

---

## O que foi feito (e nao revertido)

1. `umc_monitor_cdf.txt` criado em `kernel/umc_monitor/x64/Release/` — pode ser removido.
2. Scripts auxiliares criados na raiz do repo — **JA REMOVIDOS** (2027-01-01):
   - `build_catalog.ps1`
   - `run_makecat.ps1`
   - `check_sign_tools.ps1`

---

## Solucoes propostas (requerem acao do utilizador)

### Opcao A: Instalar inf2cat via Windows SDK
```powershell
# Via Visual Studio Installer -> Modificar -> Windows SDK Components
# Secao "Windows Driver Kit" -> "Catalog Tools"
# Ou via winget:
winget install Microsoft.WindowsSDK
```

### Opcao B: Assinar via Windows Driver Dashboard (WHQL)
Submeter o driver ao Windows Hardware Dev Center para assinaturas Microsoft.
Requer conta de programador e submissao HLK.

### Opcao C: Ignorar o .cat (test-signing apenas)
Com test-signing activo, o Windows pode aceitar drivers sem .cat assinado.
O INF referencia `CatalogFile` mas isso nao impede a instalacao em modo
de teste. **No entanto**, o INF deve ser validado com `devcon` ou
`pnputil` para confirmar que nao ha erro de parsing.

---

## Proximos passos

1. Decidir qual opcao seguir.
2. ~~Remover scripts auxiliares da raiz apos resolucao.~~ **Feito** (2027-01-01).
3. Remover `kernel/umc_monitor/x64/Release/umc_monitor_cdf.txt` apos resolucao.
4. Atualizar este documento com a resolucao escolhida.

---

**NAO** usar signtool, cert store, ou test-signing sem instrucao explicita
do utilizador. **NAO** instalar o driver sem confirmacao.