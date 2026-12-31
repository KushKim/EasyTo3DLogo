# EasyTo3DLogo

SVG, PNG 같은 2D 로고를 3D로 돌출하고, 회전 모션과 재질·조명·글로우를 입혀 VJ용 영상으로 내보내는 데스크톱 앱입니다.

Windows x64와 macOS(Apple Silicon · Intel)를 지원합니다.

## 다운로드

최신 빌드는 [GitHub Releases](https://github.com/KushKim/EasyTo3DLogo/releases)에서 받을 수 있습니다.

- Windows: `EasyTo3DLogo-Windows-x64.zip`
- macOS Apple Silicon: `EasyTo3DLogo-macOS-arm64.zip`
- macOS Intel: `EasyTo3DLogo-macOS-x64.zip`

배포본에는 FFmpeg가 포함되어 있습니다. 압축을 푼 뒤 실행 파일을 열면 됩니다.

## 주요 기능

- SVG, PNG, JPG, JPEG, WEBP 로고 불러오기
- 실제 메시 기반 3D 돌출, 구멍 유지, 베벨
- 재질 프리셋: Chrome, Gold, Silver, Dark Metal, Brushed Metal, Matte, Glossy Plastic, Glass, Holographic, Neon
- 주광, 보조광, 림 라이트, 카메라 FOV/거리/투영
- 회전, 왕복, 흔들림 모션
- 글로우, 블룸, RGB 분리
- 그린스크린, 단색, 그라데이션, 이미지, 투명 배경
- 출력: MP4 (H.264), MOV (Alpha), WebM (Alpha), PNG 시퀀스

## 소스에서 실행

Python 3.11 이상을 권장합니다. 소스 실행 시에는 FFmpeg가 PATH에 있어야 영상 출력이 됩니다.

```bash
python -m pip install -r requirements.txt
python Main.py
```

Windows에서는 OpenGL을 지원하는 GPU 드라이버가 필요합니다.

## 사용 방법

1. 로고 파일을 열거나 창에 끌어다 놓습니다.
2. **지오메트리**에서 돌출, 베벨, 회전을 조절합니다.
3. **재질**, **조명/카메라**, **효과**에서 룩을 맞춥니다.
4. **출력**에서 해상도, 배경, 포맷을 고른 뒤 렌더링합니다.

설정은 프리셋으로 저장하고 다시 불러올 수 있습니다.

## 테스트

```bash
python tests/test_mesh_engine.py
python tests/test_gpu_render.py
```

메시 테스트는 구멍과 삼각분할을 확인하고, GPU 테스트는 돌출·투명 배경·베벨 렌더를 확인합니다.

## 패키징

Windows와 macOS 배포본은 태그 `v*`를 푸시하면 GitHub Actions가 빌드합니다. 로컬에서 빌드할 때는 `FFMPEG_DIR`에 FFmpeg 실행 파일이 있는 폴더를 지정한 뒤 다음을 실행합니다.

```bash
python -m PyInstaller --noconfirm --clean SVG_VJ_Studio.spec
```

앱 아이콘은 `assets/EasyTo3DLogo.ico`, `assets/EasyTo3DLogo.icns`, `assets/EasyTo3DLogo.png`를 사용합니다.
