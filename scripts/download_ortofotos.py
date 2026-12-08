#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Baixa ortofotos recentes de São Paulo e do Rio de Janeiro na mesma grade:
tiles de 1024 x 1024 px a 0,25 m/px (256 m x 256 m), em SIRGAS 2000 / UTM 23S
(EPSG:31983), cobrindo todo o município.

  sp  Ortofotos 2023/2024 do Estado de SP (IGC-SP / FEHIDRO), GSD nativo de 25 cm.
      Fonte: camada WMS "ORTOFOTOS_SP_2023_2024" do DataGEO (SEMIL-SP), um WMS em
      cascata sobre o IDE-SP. Baixada na resolução nativa.
  rj  Mosaico de true-ortofotos 2024 do IPP (Prefeitura do Rio), GSD nativo de
      15 cm, voo do 1º semestre de 2024. Fonte: ImageServer
      "Imagens/Mosaico_2024" do IPP. Reamostrada pelo servidor para 25 cm, para
      ficar igual à de SP (e caber em disco).

Nenhuma das duas tem download dos arquivos originais, por isso os tiles vêm dos
serviços de mapa. Cada tile vira um .jpg (do jeito que o servidor entrega, sem
recompressão) com um world file .jgw. No fim são gerados um mosaico virtual
(.vrt, para abrir no QGIS/GDAL) e um índice dos tiles (CSV + GeoJSON em lon/lat).

Uso (a partir da raiz do repositório):
  python3 -I scripts/download_ortofotos.py plan     --cidade rj
  python3 -I scripts/download_ortofotos.py download --cidade rj [--workers 4] [--limit N]
  python3 -I scripts/download_ortofotos.py index    --cidade rj   # (re)gera VRT + índice

--cidade é sp por padrão. O download é retomável: tiles já baixados são pulados.
Para parar com calma, crie o arquivo STOP na pasta de saída (ou mande
SIGINT/SIGTERM); rodar de novo retoma.

Other cities of the SP state orthophoto (SP_STATE: vinhedo, valinhos, rio_preto, sorocaba,
jundiai, campinas, barueri, santana_parnaiba, cotia) download the same way, into
data/<key>_ortofotos_2023_2024. Their OSM tennis courts, in the format of
data/sp_tennis_courts.json, come from:
  python3 -I scripts/download_ortofotos.py courts --cidade campinas   # data/campinas_tennis_courts.json
"""
import argparse
import csv
import io
import json
import math
import os
import queue
import shutil
import signal
import ssl
import threading
import time
import urllib.parse
import urllib.request
from collections import deque
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape as xml_escape

from PIL import Image, ImageDraw, ImageFilter

REPO = Path(__file__).resolve().parent.parent

CITIES = {
    "sp": {
        "nome": "São Paulo",
        "out": REPO / "data" / "ortofotos_2023_2024",
        "vrt": "mosaico_2023_2024.vrt",
        "ibge": "3550308",
        "centro": (-23.5503, -46.6339),  # Praça da Sé
        "fonte": "wms",
        "url": "https://datageo.ambiente.sp.gov.br/geoimage/datageoimg/ows",
        "camada": "ORTOFOTOS_SP_2023_2024",
        "workers": 8,
    },
    "rj": {
        "nome": "Rio de Janeiro",
        "out": REPO / "data" / "rio_ortofotos_2024",
        "vrt": "mosaico_rio_2024.vrt",
        "ibge": "3304557",
        "centro": (-22.9068, -43.1729),  # Centro (Candelária)
        "fonte": "arcgis",
        "url": "https://pgeo3.rio.rj.gov.br/arcgis/rest/services/Imagens/Mosaico_2024/ImageServer",
        "camada": None,
        "workers": 4,
    },
}

# Other municipalities covered by the same SP state orthophoto (the same WMS layer as "sp"). A
# model trained on them learns the imagery of the city of São Paulo without seeing the city.
SP_STATE = {  # key: (name, IBGE code, center (lat, lon), used only to download the center first)
    "vinhedo": ("Vinhedo", "3556701", (-23.0302, -46.9833)),
    "valinhos": ("Valinhos", "3556206", (-22.9698, -46.9974)),
    "rio_preto": ("São José do Rio Preto", "3549805", (-20.8113, -49.3758)),
    "sorocaba": ("Sorocaba", "3552205", (-23.5015, -47.4526)),
    "jundiai": ("Jundiaí", "3525904", (-23.1857, -46.8978)),
    "campinas": ("Campinas", "3509502", (-22.9056, -47.0608)),
    "barueri": ("Barueri", "3505708", (-23.5057, -46.8790)),
    "santana_parnaiba": ("Santana de Parnaíba", "3547304", (-23.4439, -46.9178)),
    "cotia": ("Cotia", "3513009", (-23.6022, -46.9192)),
}
for _key, (_name, _ibge, _center) in SP_STATE.items():
    CITIES[_key] = {**CITIES["sp"], "nome": _name, "ibge": _ibge, "centro": _center,
                    "out": REPO / "data" / f"{_key}_ortofotos_2023_2024",
                    "vrt": f"mosaico_{_key}_2023_2024.vrt"}
OVERPASS_URL = "https://overpass-api.de/api/interpreter"

IBGE_URL = ("https://servicodados.ibge.gov.br/api/v3/malhas/municipios/{codigo}"
            "?formato=application/vnd.geo%2Bjson&qualidade=maxima")
USER_AGENT = "ortofotos-downloader/1.0 (python-urllib)"

RES = 0.25                    # m/pixel
TILE_PX = 1024
TILE_M = int(TILE_PX * RES)   # 256 m
SUB_M = 16                    # célula usada para decidir se um tile toca o município
JPEG_QUALITY = 85             # só vale para o ImageServer (o WMS usa o padrão do servidor)
MIN_FREE_BYTES = 3 * 1024 ** 3
RETRY_DELAYS = (10, 30, 90, 180, 300)
HTTP_TIMEOUT = 300

WKT_31983 = (
    'PROJCS["SIRGAS 2000 / UTM zone 23S",GEOGCS["SIRGAS 2000",'
    'DATUM["Sistema_de_Referencia_Geocentrico_para_las_AmericaS_2000",'
    'SPHEROID["GRS 1980",6378137,298.257222101,AUTHORITY["EPSG","7019"]],'
    'TOWGS84[0,0,0,0,0,0,0],AUTHORITY["EPSG","6674"]],'
    'PRIMEM["Greenwich",0,AUTHORITY["EPSG","8901"]],'
    'UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]],'
    'AUTHORITY["EPSG","4674"]],PROJECTION["Transverse_Mercator"],'
    'PARAMETER["latitude_of_origin",0],PARAMETER["central_meridian",-45],'
    'PARAMETER["scale_factor",0.9996],PARAMETER["false_easting",500000],'
    'PARAMETER["false_northing",10000000],UNIT["metre",1,AUTHORITY["EPSG","9001"]],'
    'AXIS["Easting",EAST],AXIS["Northing",NORTH],AUTHORITY["EPSG","31983"]]'
)

# --------------------------------------------------------------------------
# SIRGAS 2000 (GRS80) <-> UTM 23S, séries de Krüger (precisão sub-milimétrica)
# --------------------------------------------------------------------------
_A = 6378137.0
_F = 1 / 298.257222101
_N = _F / (2 - _F)
_AA = _A / (1 + _N) * (1 + _N ** 2 / 4 + _N ** 4 / 64)
_ALPHA = (_N / 2 - 2 * _N ** 2 / 3 + 5 * _N ** 3 / 16,
          13 * _N ** 2 / 48 - 3 * _N ** 3 / 5,
          61 * _N ** 3 / 240)
_BETA = (_N / 2 - 2 * _N ** 2 / 3 + 37 * _N ** 3 / 96,
         _N ** 2 / 48 + _N ** 3 / 15,
         17 * _N ** 3 / 480)
_DELTA = (2 * _N - 2 * _N ** 2 / 3 - 2 * _N ** 3,
          7 * _N ** 2 / 3 - 8 * _N ** 3 / 5,
          56 * _N ** 3 / 15)
_E = math.sqrt(_F * (2 - _F))
_K0, _LON0, _FE, _FN = 0.9996, -45.0, 500000.0, 10000000.0


def latlon_to_utm(lat, lon):
    phi = math.radians(lat)
    lam = math.radians(lon - _LON0)
    t = math.sinh(math.atanh(math.sin(phi)) - _E * math.atanh(_E * math.sin(phi)))
    xi = math.atan2(t, math.cos(lam))
    eta = math.atanh(math.sin(lam) / math.sqrt(1 + t * t))
    e = eta + sum(a * math.cos(2 * j * xi) * math.sinh(2 * j * eta) for j, a in enumerate(_ALPHA, 1))
    n = xi + sum(a * math.sin(2 * j * xi) * math.cosh(2 * j * eta) for j, a in enumerate(_ALPHA, 1))
    return _FE + _K0 * _AA * e, _FN + _K0 * _AA * n


def utm_to_latlon(east, north):
    xi = (north - _FN) / (_K0 * _AA)
    eta = (east - _FE) / (_K0 * _AA)
    xi_p = xi - sum(b * math.sin(2 * j * xi) * math.cosh(2 * j * eta) for j, b in enumerate(_BETA, 1))
    eta_p = eta - sum(b * math.cos(2 * j * xi) * math.sinh(2 * j * eta) for j, b in enumerate(_BETA, 1))
    chi = math.asin(math.sin(xi_p) / math.cosh(eta_p))
    phi = chi + sum(d * math.sin(2 * j * chi) for j, d in enumerate(_DELTA, 1))
    lam = math.atan2(math.sinh(eta_p), math.cos(xi_p))
    return math.degrees(phi), _LON0 + math.degrees(lam)


# --------------------------------------------------------------------------
# utilidades
# --------------------------------------------------------------------------
_log_lock = threading.RLock()  # reentrante: o handler de sinal também loga
_log_file = None


def log(msg):
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    with _log_lock:
        print(line, flush=True)
        if _log_file is not None:
            _log_file.write(line + "\n")
            _log_file.flush()


def _ssl_context():
    # O Python do python.org no macOS não usa o keychain do sistema; o certifi resolve.
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


_SSL_CTX = _ssl_context()


def http_get(url, timeout=HTTP_TIMEOUT):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout, context=_SSL_CTX) as resp:
        return resp.headers.get("Content-Type", ""), resp.read()


def tile_relpath(e, n):
    return f"tiles/{n}/{e}_{n}.jpg"


def tile_url(city, e, n):
    bbox = f"{e},{n},{e + TILE_M},{n + TILE_M}"
    if city["fonte"] == "wms":
        return (f"{city['url']}?SERVICE=WMS&VERSION=1.3.0&REQUEST=GetMap&LAYERS={city['camada']}"
                f"&STYLES=&CRS=EPSG:31983&BBOX={bbox}&WIDTH={TILE_PX}&HEIGHT={TILE_PX}"
                f"&FORMAT=image/jpeg&TRANSPARENT=FALSE")
    return (f"{city['url']}/exportImage?bbox={bbox}&bboxSR=31983&imageSR=31983"
            f"&size={TILE_PX},{TILE_PX}&format=jpg&compressionQuality={JPEG_QUALITY}"
            f"&interpolation=RSP_BilinearInterpolation&f=image")


def world_file_text(e, n):
    # coordenadas do CENTRO do pixel superior esquerdo
    return f"{RES}\n0.0\n0.0\n{-RES}\n{e + RES / 2:.4f}\n{n + TILE_M - RES / 2:.4f}\n"


def fmt_duration(sec):
    sec = int(sec)
    h, rem = divmod(sec, 3600)
    m, _ = divmod(rem, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m"


# --------------------------------------------------------------------------
# plano de tiles (quais tiles de 256 m tocam o município)
# --------------------------------------------------------------------------
def load_boundary(city, key):
    out = city["out"]
    path = out / f"limite_municipio_{key}_ibge_{city['ibge']}.geojson"
    if not path.exists():
        log(f"baixando limite do município (IBGE, código {city['ibge']})...")
        _, data = http_get(IBGE_URL.format(codigo=city["ibge"]), timeout=120)
        json.loads(data)  # valida antes de gravar
        path.write_bytes(data)
    gj = json.loads(path.read_text(encoding="utf-8"))
    feats = gj.get("features") or [gj]
    polys = []
    for f in feats:
        g = f.get("geometry", f)
        parts = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        for part in parts:
            polys.append([[latlon_to_utm(lat, lon) for lon, lat in ring] for ring in part])
    return polys


def plan_tiles(city, key):
    out = city["out"]
    polys = load_boundary(city, key)
    xs = [x for p in polys for x, _ in p[0]]
    ys = [y for p in polys for _, y in p[0]]
    e0 = math.floor(min(xs) / TILE_M) * TILE_M
    n0 = math.floor(min(ys) / TILE_M) * TILE_M
    e1 = math.ceil(max(xs) / TILE_M) * TILE_M
    n1 = math.ceil(max(ys) / TILE_M) * TILE_M
    nx, ny = (e1 - e0) // TILE_M, (n1 - n0) // TILE_M
    k = TILE_M // SUB_M
    mask = Image.new("L", (nx * k, ny * k), 0)
    draw = ImageDraw.Draw(mask)
    for p in polys:
        for i, ring in enumerate(p):
            pts = [((x - e0) / SUB_M, (n1 - y) / SUB_M) for x, y in ring]
            draw.polygon(pts, fill=255 if i == 0 else 0, outline=255)
    mask = mask.filter(ImageFilter.MaxFilter(3))  # folga de 1 célula (16 m) na divisa

    ce, cn = latlon_to_utm(*city["centro"])
    tiles = []
    for j in range(ny):
        for i in range(nx):
            if mask.crop((i * k, j * k, (i + 1) * k, (j + 1) * k)).getbbox():
                tiles.append((e0 + i * TILE_M, n1 - (j + 1) * TILE_M))
    tiles.sort(key=lambda t: (t[0] + TILE_M / 2 - ce) ** 2 + (t[1] + TILE_M / 2 - cn) ** 2)

    with open(out / "plano_tiles.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ordem", "e_min", "n_min", "arquivo"])
        for idx, (e, n) in enumerate(tiles):
            w.writerow([idx, e, n, tile_relpath(e, n)])
    return tiles


def load_plan(city, key):
    path = city["out"] / "plano_tiles.csv"
    if not path.exists():
        return plan_tiles(city, key)
    with open(path, newline="") as f:
        return [(int(r["e_min"]), int(r["n_min"])) for r in csv.DictReader(f)]


# --------------------------------------------------------------------------
# download
# --------------------------------------------------------------------------
class Downloader:
    def __init__(self, city, workers, todo, total_planned, already):
        self.city, self.out, self.workers = city, city["out"], workers
        self.total_planned = total_planned
        self.already = already
        self.q = queue.Queue()
        for t in todo:
            self.q.put(t)
        self.n_todo = len(todo)
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.done = 0
        self.bytes = 0
        self.errors = 0
        self.consec_fail = 0
        self.pause_until = 0.0
        self.failed = []
        self.blank = []
        self.stamps = deque(maxlen=400)

    def request_stop(self, reason):
        if not self.stop.is_set():
            log(f"parando: {reason} (tiles em andamento terminam primeiro)")
            self.stop.set()

    def _wait_pause(self):
        while not self.stop.is_set():
            with self.lock:
                left = self.pause_until - time.time()
            if left <= 0:
                return
            self.stop.wait(min(left, 5))

    def _note_failure(self, e, n, exc):
        with self.lock:
            self.errors += 1
            self.consec_fail += 1
            trip = self.consec_fail >= 2 * self.workers and time.time() > self.pause_until
            if trip:
                self.pause_until = time.time() + 300
                self.consec_fail = 0
        log(f"erro no tile {e},{n}: {str(exc)[:200]}")
        if trip:
            log("muitas falhas seguidas: servidor instável, pausando 5 min")

    def _fetch(self, e, n):
        ctype, data = http_get(tile_url(self.city, e, n))
        if not ctype.startswith("image/jpeg") or not data.startswith(b"\xff\xd8"):
            raise RuntimeError(f"resposta não é JPEG ({ctype}): "
                               + data[:300].decode("utf-8", "replace").replace("\n", " "))
        im = Image.open(io.BytesIO(data))
        im.load()  # decodifica tudo: pega JPEG truncado
        if im.size != (TILE_PX, TILE_PX):
            raise RuntimeError(f"tamanho inesperado {im.size}")
        lo, hi = im.convert("L").getextrema()
        return data, lo >= 250 or hi <= 5  # todo branco/preto = sem dado (ou falha silenciosa)

    def _save(self, e, n, data):
        path = self.out / tile_relpath(e, n)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.with_suffix(".jgw").write_text(world_file_text(e, n))
        tmp = path.with_suffix(".jpg.part")
        tmp.write_bytes(data)
        os.replace(tmp, path)  # o .jpg só aparece completo

    def worker(self):
        while not self.stop.is_set():
            try:
                e, n = self.q.get_nowait()
            except queue.Empty:
                return
            for attempt in range(len(RETRY_DELAYS) + 1):
                self._wait_pause()
                if self.stop.is_set():
                    return
                try:
                    data, is_blank = self._fetch(e, n)
                    if is_blank and attempt < 2:
                        raise RuntimeError("tile sem imagem (todo branco/preto), tentando de novo")
                    self._save(e, n, data)
                    with self.lock:
                        self.done += 1
                        self.bytes += len(data)
                        self.consec_fail = 0
                        self.stamps.append(time.time())
                        if is_blank:
                            self.blank.append((e, n))
                    break
                except Exception as exc:  # noqa: BLE001 - qualquer falha de rede/servidor
                    self._note_failure(e, n, exc)
                    if attempt < len(RETRY_DELAYS) and self.stop.wait(RETRY_DELAYS[attempt]):
                        return
            else:
                with self.lock:
                    self.failed.append((e, n))

    def progress(self):
        with self.lock:
            done, nbytes, errors = self.done, self.bytes, self.errors
            stamps = list(self.stamps)
        msg = (f"{self.already + done}/{self.total_planned} tiles "
               f"({100 * (self.already + done) / self.total_planned:.1f}%) | "
               f"nesta execução: {done} ({nbytes / 1e6:.0f} MB), {errors} erros")
        if len(stamps) >= 10:
            rate = (len(stamps) - 1) / max(stamps[-1] - stamps[0], 1e-6)  # tiles/s
            left = self.n_todo - done
            msg += f" | {rate * 60:.1f} tiles/min | ETA {fmt_duration(left / rate)}"
        log(msg)

    def run(self):
        threads = [threading.Thread(target=self.worker, daemon=True) for _ in range(self.workers)]
        for t in threads:
            t.start()
        last = time.time()
        stop_file = self.out / "STOP"
        while any(t.is_alive() for t in threads):
            time.sleep(2)
            if stop_file.exists():
                self.request_stop("arquivo STOP encontrado")
            if shutil.disk_usage(self.out).free < MIN_FREE_BYTES:
                self.request_stop("menos de 3 GB livres em disco")
            if time.time() - last >= 60:
                self.progress()
                last = time.time()
        self.progress()


def cmd_download(args, city, key):
    out = city["out"]
    lock = out / "download.pid"
    if lock.exists():
        try:
            other = int(lock.read_text().strip())
            os.kill(other, 0)  # só testa se o processo existe
        except (ValueError, ProcessLookupError):
            pass  # trava velha de uma execução que já acabou
        except PermissionError:
            raise SystemExit(f"outro download parece estar rodando (pid {other}); veja {lock}")
        else:
            raise SystemExit(f"outro download já está rodando (pid {other}); "
                             f"para pará-lo: touch {out / 'STOP'}")
    lock.write_text(str(os.getpid()))
    if (out / "STOP").exists():
        (out / "STOP").unlink()  # STOP de uma parada anterior: rodar de novo = retomar
        log("arquivo STOP antigo removido")
    try:
        _download(args, city, key)
    finally:
        lock.unlink(missing_ok=True)


def _download(args, city, key):
    out = city["out"]
    workers = args.workers or city["workers"]
    tiles = load_plan(city, key)
    pending = [t for t in tiles if not (out / tile_relpath(*t)).exists()]
    already = len(tiles) - len(pending)
    todo = pending[:args.limit] if args.limit else pending
    log(f"{city['nome']} | {len(tiles)} tiles planejados, {already} já baixados, "
        f"{len(todo)} na fila | {workers} conexões")
    if not todo:
        log("nada a baixar")
    else:
        dl = Downloader(city, workers, todo, len(tiles), already)
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *_: dl.request_stop("sinal recebido"))
        dl.run()
        with open(out / "falhas.txt", "a") as f:
            for e, n in dl.failed:
                f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S}\t{e}\t{n}\t{tile_relpath(e, n)}\n")
        if dl.blank:
            with open(out / "tiles_brancos.txt", "a") as f:
                for e, n in dl.blank:
                    f.write(f"{e}\t{n}\t{tile_relpath(e, n)}\n")
        log(f"fim da execução: {dl.done} baixados, {len(dl.failed)} falharam "
            f"(rode de novo para tentar), {len(dl.blank)} sem imagem")
    build_outputs(city)


# --------------------------------------------------------------------------
# índice + mosaico virtual
# --------------------------------------------------------------------------
def scan_tiles(out):
    tiles = []
    for p in (out / "tiles").glob("*/*.jpg"):
        try:
            e, n = (int(v) for v in p.stem.split("_"))
        except ValueError:
            continue
        tiles.append((e, n))
    return sorted(tiles, key=lambda t: (-t[1], t[0]))


def build_outputs(city):
    out = city["out"]
    tiles = scan_tiles(out)
    if not tiles:
        return
    emin = min(e for e, _ in tiles)
    emax = max(e for e, _ in tiles) + TILE_M
    nmin = min(n for _, n in tiles)
    nmax = max(n for _, n in tiles) + TILE_M
    width, height = (emax - emin) * TILE_PX // TILE_M, (nmax - nmin) * TILE_PX // TILE_M

    lines = [f'<VRTDataset rasterXSize="{width}" rasterYSize="{height}">',
             f'  <SRS dataAxisToSRSAxisMapping="1,2">{xml_escape(WKT_31983)}</SRS>',
             f"  <GeoTransform>{emin:.4f}, {RES}, 0.0, {nmax:.4f}, 0.0, {-RES}</GeoTransform>"]
    for band, interp in ((1, "Red"), (2, "Green"), (3, "Blue")):
        lines.append(f'  <VRTRasterBand dataType="Byte" band="{band}">')
        lines.append(f"    <ColorInterp>{interp}</ColorInterp>")
        for e, n in tiles:
            xoff = (e - emin) * TILE_PX // TILE_M
            yoff = (nmax - n - TILE_M) * TILE_PX // TILE_M
            lines.append(
                f'    <SimpleSource><SourceFilename relativeToVRT="1">{tile_relpath(e, n)}</SourceFilename>'
                f"<SourceBand>{band}</SourceBand>"
                f'<SourceProperties RasterXSize="{TILE_PX}" RasterYSize="{TILE_PX}" DataType="Byte" '
                f'BlockXSize="{TILE_PX}" BlockYSize="1"/>'
                f'<SrcRect xOff="0" yOff="0" xSize="{TILE_PX}" ySize="{TILE_PX}"/>'
                f'<DstRect xOff="{xoff}" yOff="{yoff}" xSize="{TILE_PX}" ySize="{TILE_PX}"/></SimpleSource>')
        lines.append("  </VRTRasterBand>")
    lines.append("</VRTDataset>")
    tmp = out / (city["vrt"] + ".part")
    tmp.write_text("\n".join(lines) + "\n")
    os.replace(tmp, out / city["vrt"])

    features = []
    with open(out / "indice_tiles.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arquivo", "e_min", "n_min", "e_max", "n_max",
                    "lon_min", "lat_min", "lon_max", "lat_max"])
        for e, n in tiles:
            ring = [utm_to_latlon(x, y) for x, y in
                    ((e, n), (e + TILE_M, n), (e + TILE_M, n + TILE_M), (e, n + TILE_M))]
            lats = [c[0] for c in ring]
            lons = [c[1] for c in ring]
            w.writerow([tile_relpath(e, n), e, n, e + TILE_M, n + TILE_M,
                        f"{min(lons):.7f}", f"{min(lats):.7f}", f"{max(lons):.7f}", f"{max(lats):.7f}"])
            coords = [[round(lon, 7), round(lat, 7)] for lat, lon in ring]
            features.append({"type": "Feature",
                             "properties": {"arquivo": tile_relpath(e, n), "e_min": e, "n_min": n},
                             "geometry": {"type": "Polygon", "coordinates": [coords + [coords[0]]]}})
    with open(out / "indice_tiles.geojson", "w") as f:
        json.dump({"type": "FeatureCollection", "features": features}, f)
    log(f"índice e mosaico atualizados: {len(tiles)} tiles, {city['vrt']} ({width} x {height} px)")


def cmd_courts(city, key):
    """Writes data/<key>_tennis_courts.json: the OSM features whose sport tag contains "tennis",
    with their centers, in the format of data/sp_tennis_courts.json. The query covers the
    bounding box of the planned tiles, not just the municipality, so that a court just across
    the border still labels the border tile that contains it."""
    dest = REPO / "data" / f"{key}_tennis_courts.json"
    if dest.exists():
        log(f"{dest.name} already exists; delete it to download it again")
        return
    tiles = load_plan(city, key)
    e0, n0 = min(e for e, _ in tiles), min(n for _, n in tiles)
    e1, n1 = max(e for e, _ in tiles) + TILE_M, max(n for _, n in tiles) + TILE_M
    corners = [utm_to_latlon(e, n) for e in (e0, e1) for n in (n0, n1)]
    pad = 0.005  # degrees, about 500 m of margin
    bbox = (min(c[0] for c in corners) - pad, min(c[1] for c in corners) - pad,
            max(c[0] for c in corners) + pad, max(c[1] for c in corners) + pad)
    query = '[out:json][timeout:300];nwr["sport"~"tennis"](%.6f,%.6f,%.6f,%.6f);out center;' % bbox
    body = urllib.parse.urlencode({"data": query}).encode()
    for attempt, delay in enumerate((60, 180, 0), 1):
        try:
            req = urllib.request.Request(OVERPASS_URL, data=body, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=400, context=_SSL_CTX) as resp:
                data = resp.read()
            elements = json.loads(data)["elements"]  # validates before writing
            break
        except Exception as exc:  # noqa: BLE001 - the public Overpass server is often busy
            log(f"Overpass attempt {attempt} failed: {str(exc)[:200]}")
            if not delay:
                raise
            time.sleep(delay)
    dest.write_bytes(data)
    n_tennis = sum(el.get("tags", {}).get("sport") == "tennis" for el in elements)
    log(f"{dest.name}: {len(elements)} OSM features, {n_tennis} of them with sport=tennis")


def cmd_plan(city, key):
    tiles = plan_tiles(city, key)
    km2 = len(tiles) * TILE_M * TILE_M / 1e6
    log(f"{city['nome']}: {len(tiles)} tiles de {TILE_M} m ({km2:.0f} km² de cobertura) "
        f"gravados em plano_tiles.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["plan", "download", "index", "courts"])
    ap.add_argument("--cidade", choices=sorted(CITIES), default="sp", help="city key (default: sp)")
    ap.add_argument("--out", type=Path, help="pasta de saída (padrão: data/<pasta da cidade>)")
    ap.add_argument("--workers", type=int, default=0,
                    help="conexões simultâneas (padrão: 8 em SP, 4 no Rio)")
    ap.add_argument("--limit", type=int, default=0, help="baixa só os N próximos tiles (teste)")
    args = ap.parse_args()

    city = dict(CITIES[args.cidade])
    if args.out:
        city["out"] = args.out
    city["out"].mkdir(parents=True, exist_ok=True)
    global _log_file
    _log_file = open(city["out"] / "download.log", "a", encoding="utf-8")

    if args.command == "plan":
        cmd_plan(city, args.cidade)
    elif args.command == "download":
        cmd_download(args, city, args.cidade)
    elif args.command == "courts":
        cmd_courts(city, args.cidade)
    else:
        build_outputs(city)


if __name__ == "__main__":
    main()
