# Ortofotos 2024: município do Rio de Janeiro

Mosaico de true-ortofotos RGB do IPP (Instituto Pereira Passos, Prefeitura do Rio). O voo, que incluiu levantamento LiDAR, foi feito no 1º semestre de 2024, com GSD nativo de 15 cm.

Foi baixado **reamostrado para 25 cm**, na mesma grade das ortofotos de São Paulo (`../ortofotos_2023_2024`). Assim as duas cidades têm a mesma resolução, e cabem juntas no disco.

Existe também um `Mosaico_2025` no mesmo servidor. Ele não foi usado porque tem só 56 cm, aparenta ser imagem de satélite e é visivelmente borrado. Para quadras de tênis, o de 2024 é muito melhor.

- **Fonte:** ImageServer `https://pgeo3.rio.rj.gov.br/arcgis/rest/services/Imagens/Mosaico_2024/ImageServer`, via `exportImage` em JPEG com qualidade 85 e interpolação bilinear.
- **Crédito:** Instituto Pereira Passos, PCRJ.
- **Como foi baixado:** com `scripts/download_ortofotos.py --cidade rj`.
- **Recorte:** todos os tiles de 256 m que tocam o limite municipal do IBGE (código 3304557), incluindo as ilhas. São 19.128 tiles, cerca de 1.254 km².
- **CRS:** SIRGAS 2000 / UTM 23S (EPSG:31983).
- **Situação:** download concluído em 03/12/2026 às 04:12. Os 19.128 tiles estão completos, nenhum falhou e nenhum veio sem imagem. Ocupam cerca de 4,9 GB.

## Conferência

- **Cobertura:** na `visao_geral.jpg` não falta nenhum tile, e o litoral da imagem coincide com o limite do IBGE.
- **Georreferenciamento:** foram sorteadas 8 quadras de tênis de `rio_tennis_courts.json`. O centro de cada quadra no OSM, convertido para UTM, cai em cima da quadra na imagem, com erro de cerca de 1 m.
- **Áreas sem imagem:** o mosaico do IPP cobre só uma faixa de mar junto ao litoral. Além dela, o servidor devolve **branco** (RGB 255). Cerca de 570 tiles do litoral e das ilhas têm parte branca, e 29 são mais da metade brancos.
- **Água:** a água sai quase **preta**, mas é imagem de verdade, não falta de dado.

## Arquivos

| Caminho | Conteúdo |
|---|---|
| `tiles/<n_min>/<e_min>_<n_min>.jpg` | Tile de 1024 × 1024 px a 0,25 m/px (256 m × 256 m). O nome é o canto inferior esquerdo em UTM. O `.jgw` ao lado é o world file. |
| `mosaico_rio_2024.vrt` | Mosaico virtual: abre no QGIS/GDAL como uma camada só. |
| `visao_geral.jpg` | O município inteiro com 16 px por tile (1 px = 16 m) e o limite do IBGE em amarelo. Serve para conferir a cobertura. |
| `conferencia_quadras_osm.jpg` | As 8 quadras do OSM sorteadas na conferência, em janelas de 64 m. A cruz vermelha marca o centro de cada quadra no OSM. |
| `indice_tiles.csv` / `.geojson` | Extensão de cada tile em UTM e em lon/lat, para cruzar com o OSM (`rio_tennis_courts.json`). |
| `plano_tiles.csv` | Todos os tiles planejados, na ordem de download (do Centro para fora). |
| `limite_municipio_rj_ibge_3304557.geojson` | Limite municipal usado no recorte. |
| `download.log`, `falhas.txt`, `tiles_brancos.txt` | Progresso, tiles que falharam e tiles sem imagem. O `tiles_brancos.txt` só é criado quando algum tile vem sem imagem, e nesta execução nenhum veio. |

## Retomar, parar e acompanhar

Os comandos abaixo rodam a partir da raiz do repositório.

```bash
tail -f data/rio_ortofotos_2024/download.log                          # progresso
touch data/rio_ortofotos_2024/STOP                                    # parar com calma
python3 -I scripts/download_ortofotos.py download --cidade rj         # retomar
python3 -I scripts/download_ortofotos.py index --cidade rj            # gerar de novo o VRT e os índices
```
