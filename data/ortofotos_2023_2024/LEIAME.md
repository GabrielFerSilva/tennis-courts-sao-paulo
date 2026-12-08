# Ortofotos 2023/2024: município de São Paulo

Ortofotos RGB (cor natural) do aerolevantamento 2023/2024 do Estado de São Paulo, com GSD de 25 cm. Na RMSP o levantamento é do projeto FEHIDRO 2020-AT-817, publicado pelo IGC-SP. É o levantamento mais recente que cobre a cidade inteira. O anterior, da Prefeitura, é de 2020: tem 10 cm e está no GeoSampa.

- **Fonte:** camada WMS `ORTOFOTOS_SP_2023_2024` do DataGEO (SEMIL-SP), `https://datageo.ambiente.sp.gov.br/geoimage/datageoimg/ows`, que repassa o serviço do IDE-SP.
- **Metadados:** IDE-SP `86bc2552-5c53-49e3-b8fe-7cb7cd0b9181` (estado) e `d5fd27c7-633e-46ef-a024-9a49c7f9f03a` (FEHIDRO RMSP).
- **Crédito:** IGC / SEMIL, Governo do Estado de São Paulo (DataGEO / IDE-SP).
- **Como foi baixado:** com `scripts/download_ortofotos.py`. Os arquivos originais não estão disponíveis para download, então cada tile é um GetMap em JPEG na resolução nativa. O JPEG é reencodado pelo servidor, com perda leve.
- **Recorte:** todos os tiles de 256 m que tocam o limite municipal do IBGE (código 3550308). São 24.071 tiles, cerca de 1.578 km².
- **CRS:** SIRGAS 2000 / UTM 23S (EPSG:31983).
- **Situação:** download concluído em 03/12/2026 às 10:31. Os 24.071 tiles estão completos, nenhum falhou e nenhum veio em branco. Ocupam cerca de 5,2 GB.

## Conferência

- **Cobertura:** na `visao_geral.jpg` não falta nenhum tile. O limite do IBGE coincide com as margens das represas Billings e Guarapiranga.
- **Áreas sem imagem:** não há nenhuma.
  - Nenhum tile tem trecho preto.
  - Só 17 tiles têm mais de 1% de branco, no máximo 13%. Esse branco é telhado de galpão logístico de verdade, no noroeste da cidade, perto do Rodoanel.
- **Georreferenciamento:** conferido com 30% baixado. Foram sorteadas 8 quadras de tênis do OSM no centro expandido.
  - Em 7 delas, o centro do OSM convertido para UTM cai em cima da quadra.
  - Na oitava, o ponto do OSM está uns 15 m fora, sob árvores, ao lado de uma quadra poliesportiva. É imprecisão do mapeamento no OSM, não da imagem.
- **Prédios inclinados:** a ortofoto não é true-ortho, então os prédios altos aparecem inclinados. Eles podem cobrir parte de uma quadra vizinha.
- **Blocos de voo:** o mosaico junta voos diferentes, então alguns blocos têm tom de cor diferente. Um bloco no centro-oeste é mais escuro e saturado. O extremo sul (Parelheiros e Marsilac) também é escuro, mas porque é quase todo mata. Comparei recortes em resolução total dessas regiões, e a nitidez é a mesma em todas.

## Arquivos

| Caminho | Conteúdo |
|---|---|
| `tiles/<n_min>/<e_min>_<n_min>.jpg` | Tile de 1024 × 1024 px a 0,25 m/px (256 m × 256 m). O nome é o canto inferior esquerdo em UTM. O `.jgw` ao lado é o world file. |
| `mosaico_2023_2024.vrt` | Mosaico virtual: abre no QGIS/GDAL como uma camada só. É gerado de novo ao fim de cada execução, ou com o comando `index`. |
| `visao_geral.jpg` | O município inteiro com 16 px por tile (1 px = 16 m) e o limite do IBGE em amarelo. Serve para conferir a cobertura. |
| `conferencia_quadras_osm.jpg` | As 8 quadras do OSM sorteadas na conferência, em janelas de 64 m. A cruz vermelha marca o centro de cada quadra no OSM. A primeira é a que tem o ponto do OSM fora do lugar. |
| `indice_tiles.csv` / `.geojson` | Extensão de cada tile em UTM e em lon/lat (SIRGAS 2000), para cruzar com o OSM. |
| `plano_tiles.csv` | Todos os tiles planejados, na ordem de download (do centro para fora). |
| `limite_municipio_sp_ibge_3550308.geojson` | Limite municipal usado no recorte. |
| `download.log`, `falhas.txt`, `tiles_brancos.txt` | Progresso, tiles que falharam e tiles que vieram todos brancos. O `tiles_brancos.txt` só é criado quando algum tile vem branco, e nesta execução nenhum veio. |

Para converter um pixel (coluna, linha) de um tile em coordenada:
`E = e_min + (col + 0,5) × 0,25` e `N = n_min + 256 − (lin + 0,5) × 0,25`.

## Retomar, parar e acompanhar

Os comandos abaixo rodam a partir da raiz do repositório.

```bash
# acompanhar o progresso
tail -f data/ortofotos_2023_2024/download.log

# parar com calma: os tiles em andamento terminam antes
touch data/ortofotos_2023_2024/STOP

# retomar ou tentar de novo os que falharam (pula o que já existe)
python3 -I scripts/download_ortofotos.py download --workers 8

# gerar de novo o VRT e os índices
python3 -I scripts/download_ortofotos.py index
```
