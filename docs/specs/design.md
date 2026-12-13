# 設計書: フェイスランナー

- バージョン: v0.8
- 対応する要求仕様書: docs/specs/requirements.md v1.3

> 前提: 言語は Python 3.10 以上、ライブラリは OpenCV・NumPy・PyQt5 とする（AGENTS.md の例のとおり。AGENTS.md の〈 〉が未記入のため、チームで確定させること）。標準ライブラリ（random, json, enum, dataclasses, time, pathlib など）は使ってよいものとする。

## 1. 全体構成（モジュール構成図）
5つのモジュールに分ける。矢印はデータの流れ（→ の先が受け取る側）。

```
            ┌────────────────────┐
            │ M1 カメラ入力       │  camera.read() → Frame（BGR, 左右反転済み）
            │ vision/camera.py   │
            └─────────┬──────────┘
                      │ Frame
                      ▼
            ┌────────────────────┐
            │ M2 顔検出・方向判定 │  FaceController.process(Frame) → FaceResult
            │ vision/face_control│
            └─────────┬──────────┘
                      │ FaceResult（検出有無・検出枠・方向）
                      ▼
┌────────────────────────────────────────────┐      ┌────────────────────┐
│ M5 画面遷移・アプリ本体                      │      │ M3 ゲームロジック    │
│ app/screen_flow.py（状態機械, GUI非依存）    │─────▶│ game/config.py      │
│ app/main_window.py（PyQt5, キー入力・ループ）│ dt,  │ game/session.py     │
│ main.py（起動）                              │ Face │ GameSession.update  │
└───────┬────────────────────────────────────┘Result└─────────┬──────────┘
        │ GameSession, Frame, 検出枠                           │ 状態（読み取りのみ）
        ▼                                                      │
┌────────────────────┐◀─────────────────────────────────────────┘
│ M4 ゲーム画面描画    │  render_field(...) → np.ndarray（BGR）
│ ui/renderer.py      │
└────────────────────┘
```

- M1 カメラ入力（担当者: 堀田）
- M2 顔検出・方向判定（担当者: 堀田）
- M3 ゲームロジック（難易度設定の読み込みを含む）（担当者: 渡部）
- M4 ゲーム画面描画（担当者: 渡部）
- M5 画面遷移・アプリ本体（担当者: 田村）

## 2. モジュールと責務
| モジュール（ファイル） | 責務 | 担当者 | 依存してよいもの |
|------------------------|------|--------|------------------|
| M1 カメラ入力（`facerunner/vision/camera.py`） | カメラを開く・1フレーム読む・閉じる。読んだ画像を左右反転して返す。取得できないときは None を返す | 堀田 | OpenCV, NumPy |
| M2 顔検出・方向判定（`facerunner/vision/face_control.py`） | Haar Cascade で顔を検出し、最も大きい顔を選び、映像中央からのずれの方向を判定する | 堀田 | OpenCV, NumPy |
| M3 ゲームロジック（`facerunner/game/config.py`, `facerunner/game/session.py`, `config/difficulty.json`） | 難易度設定 JSON の読み込み。ライフ・スコア・プレイヤー・敵・背景スクロール・無敵時間・顔未検出による停止を、経過時間 dt ごとに更新する | 渡部 | 標準ライブラリのみ（M2 の `FaceResult` 型を引数として受け取る） |
| M4 ゲーム画面描画（`facerunner/ui/renderer.py`） | GameSession の状態から、ゲーム画面（背景・プレイヤー・敵・ライフ・スコア）を1枚の BGR 画像に描く。カメラ画像から、カメラ映像と検出枠を別の BGR 画像に描く。状態は変更しない | 渡部 | OpenCV, NumPy, M3（読み取りのみ） |
| M5 画面遷移・アプリ本体（`facerunner/app/screen_flow.py`, `facerunner/app/main_window.py`, `main.py`） | 画面1・2・4・5とカメラエラーの遷移、キー入力の解釈、メインループ（カメラ読み込み→顔検出→更新→描画）、フルスクリーン表示と画面の配置（ゲーム画面とその外枠のカメラ映像）、日本語の文字やダイアログの表示 | 田村 | PyQt5, M1〜M4 |

依存の向きは M5 → M1〜M4、M4 → M3、M3 → M2（型のみ）とし、逆向きの依存（例: M3 が PyQt5 や M5 を import する）は禁止する。

顔未検出時は、堀田が M2 で検出結果を返し、渡部が M3 で進行の停止・再開を判定し、田村が M5 で警告を表示する。カメラ映像を取得できない場合は、堀田が M1 で取得失敗を返し、田村が M5 でエラー表示と終了を扱う。

## 3. データ構造

### 3.1 画像
| 名前 | 表現 | 説明 |
|------|------|------|
| Frame（カメラ画像） | `np.ndarray`, shape `(h, w, 3)`, `dtype=uint8`, BGR | M1 が返す。**左右反転済み**（鏡のように見える向き）。M2 の判定と M4 の表示は同じ Frame を使う。サイズはカメラ依存（例: 640×480） |
| Canvas（ゲーム画面） | `np.ndarray`, shape `(CANVAS_HEIGHT, CANVAS_WIDTH, 3)`, `dtype=uint8`, BGR | M4 が返す。M5 が QImage に変換して表示する |

### 3.2 座標系
- すべて画像座標（原点は左上、x は右向き、y は下向き、単位ピクセル）。
- ゲーム画面の定数（`facerunner/game/session.py` に定義）:
  - `FIELD_WIDTH = 800`, `FIELD_HEIGHT = 450`: プレイ領域（プレイヤーと敵が動く範囲）。速度の単位「画面幅/秒」はこの `FIELD_WIDTH` を基準とする。
  - `HUD_HEIGHT = 40`: プレイ領域の上に置くライフ・スコア表示の帯の高さ。
  - `CANVAS_WIDTH = 800`, `CANVAS_HEIGHT = 490`（= HUD_HEIGHT + FIELD_HEIGHT）。
  - `PLAYER_SIZE = 48`, `ENEMY_SIZE = 40`（正方形の1辺、ピクセル）。
  - プレイヤーの初期位置: 左上が `(80, (FIELD_HEIGHT - PLAYER_SIZE) / 2)`。
- GameSession が持つ座標はプレイ領域内の座標（HUD を含まない）。M4 が描画時に y に `HUD_HEIGHT` を足す。

### 3.3 型
```text
FaceBox   = tuple[int, int, int, int]        # (x, y, w, h)。Frame 上のピクセル座標
Direction = tuple[int, int]                  # (dx, dy)。各 -1 / 0 / +1。dx=+1 は右、dy=+1 は下

@dataclass(frozen=True) FaceResult            # M2 が定義
    detected: bool                            # 顔が1つ以上検出されたか
    box: FaceBox | None                       # 操作に使う顔（最大面積）。未検出なら None
    direction: Direction                      # 未検出なら (0, 0)

class Difficulty(Enum)                        # M3 が定義
    EASY = "easy"     # 表示名「かんたん」
    NORMAL = "normal" # 表示名「ふつう」
    HARD = "hard"     # 表示名「むずかしい」
    label: str (プロパティ) → 表示名

@dataclass(frozen=True) DifficultyParams      # M3 が定義
    scroll_speed: float    # 画面幅/秒
    spawn_interval: float  # 秒
    enemy_speed: float     # 画面幅/秒

@dataclass Rect                               # M3 が定義
    x: float; y: float; w: float; h: float    # プレイ領域内の座標
    intersects(other: Rect) -> bool           # 重なり（辺が接するだけは含めない）

class Screen(Enum)                            # M5 が定義
    TITLE, PLAYING, CONFIRM_EXIT, GAME_OVER, CAMERA_ERROR, EXITED

class Key(Enum)                               # M5 が定義（GUI 非依存のキー）
    UP, DOWN, LEFT, RIGHT, ENTER, Q
```

### 3.4 難易度設定ファイル（`config/difficulty.json`）
要求仕様書 AC-001-3 の値（「ふつう」を基準に倍率を掛けた値）をそのまま書く。

```json
{
  "easy":   { "scroll_speed": 0.14, "spawn_interval": 2.6, "enemy_speed": 0.21 },
  "normal": { "scroll_speed": 0.20, "spawn_interval": 2.0, "enemy_speed": 0.30 },
  "hard":   { "scroll_speed": 0.26, "spawn_interval": 1.4, "enemy_speed": 0.39 }
}
```

### 3.5 ゲーム共通の定数（M3）
| 定数 | 値 | 根拠 |
|------|----|------|
| `INITIAL_LIFE` | 3 | AC-004-1 |
| `PLAYER_SPEED` | 0.5（画面幅/秒） | AC-003-1 |
| `INVINCIBLE_SECONDS` | 2.0 | AC-004-3 |
| `FACE_LOST_SECONDS` | 1.0 | AC-003-3 |
| `BLINK_PERIOD` | 0.2 秒（0.1秒表示・0.1秒非表示） | AC-004-3 の「点滅」の具体化（設計で決定） |

## 4. 公開インタフェース

### DES-001: `Camera`（M1）
- シグネチャ:
  ```python
  class Camera:
      def __init__(self, device_index: int = 0) -> None
      def open(self) -> bool
      def read(self) -> np.ndarray | None
      def release(self) -> None
      @property
      def is_opened(self) -> bool
  ```
- 入力 / 出力:
  - `open()`: カメラを開く。開けたら True、開けなければ False。すでに開いていれば何もせず True。
  - `read()`: 1フレーム読み、**左右反転した** Frame（BGR, uint8, (h, w, 3)）を返す。開いていない・読めないときは None。
  - `release()`: カメラを閉じる。開いていなくてもエラーにしない。
- 事前条件 / 事後条件: `read()` が None を返したら、呼び出し側は「カメラ映像を取得できない」と扱う（AC-003-7）。macOS でアクセス許可がない場合は `open()` が True でも `read()` が None になることがあるため、「取得できる」の判定は `open()` と最初の `read()` の両方の成功とする。
- 例外: 送出しない（失敗は戻り値で表す）。
- 担当者: 堀田
- 対応REQ: REQ-002（AC-002-1）, REQ-003（AC-003-6, AC-003-7）, REQ-005（AC-005-2 のリトライ時）

### DES-002: `FaceDetector.detect`（M2）
- シグネチャ:
  ```python
  class FaceDetector:
      def __init__(self, cascade_path: str | None = None,
                   scale_factor: float = 1.1, min_neighbors: int = 3,
                   min_size: tuple[int, int] = (60, 60)) -> None
      def detect(self, frame: np.ndarray) -> list[FaceBox]
  ```
- 入力 / 出力:
  - `cascade_path` が None のときは OpenCV 付属の `cv2.data.haarcascades + "haarcascade_frontalface_default.xml"` を使う。
  - `detect(frame)`: BGR, uint8, (h, w, 3) の画像を受け取り、内部でグレースケール化し、CLAHE（`clipLimit=2.0`, `tileGridSize=(8, 8)`）でコントラストを補正してから検出した顔の枠のリストを返す（順序は不定）。顔がなければ空リスト。CLAHE は暗い条件（モニタの光だけ）の画像でも顔の明暗差を出すために入れる。
  - 検出パラメータの値は、AC-003-2（20枚中16枚以上）と NFR-001（15fps以上）を満たすように実装時に調整し、決めた値を本書に追記する。
  - 決めた値（T-007、2026-12-07）: `scale_factor=1.1`, `min_neighbors=3`, `min_size=(60, 60)`。`data/test_images/faces/` の20枚（T-006 で bright_near_05 を別カットに差し替えた後）で 16/20 で合格（bright_near 4/5, bright_far 3/5, dark_near 5/5, dark_far 4/5。合格基準ちょうどで余裕はない）。1920×1080 の画像1枚の `FaceController.process` が約25ms（約40fps）。CLAHE なしでは、同じ20枚で `scale_factor` 1.05〜1.3・`min_neighbors` 2〜8・`min_size` 30〜160 を試して最高 15/20（`scale_factor=1.1`, `min_neighbors=2`）だった。
- 事前条件 / 事後条件: `frame` は 3チャンネル uint8。返す枠はすべて画像内に収まる。
- 例外: モデルファイルを読めないとき `FaceDetectorError` を送出する（コンストラクタで）。`frame` の形式が違うとき `ValueError`。
- 担当者: 堀田
- 対応REQ: REQ-003（AC-003-2）, NFR-001

### DES-003: `select_target`（M2）
- シグネチャ: `def select_target(boxes: list[FaceBox]) -> FaceBox | None`
- 入力 / 出力: 検出枠のリストから面積（w × h）が最大の枠を返す。空リストなら None。面積が同じ枠が複数あるときはリストの先頭側を返す。
- 事前条件 / 事後条件: 入力のリストは変更しない。
- 例外: なし。
- 担当者: 堀田
- 対応REQ: REQ-003（AC-003-4, AC-003-2 の「操作に使う検出枠」）

### DES-004: `judge_direction`（M2）
- シグネチャ:
  ```python
  def judge_direction(box: FaceBox, frame_size: tuple[int, int],
                      dead_zone: float = 0.10) -> Direction
  ```
- 入力 / 出力:
  - `frame_size` は `(width, height)`。
  - 枠の中心 `(cx, cy) = (x + w/2, y + h/2)` と映像中央 `(W/2, H/2)` の差を求め、`|cx - W/2| > dead_zone × W` なら dx = 符号（右なら +1、左なら -1）、そうでなければ 0。y も同様に `H` を使って dy を求める。
  - 両軸とも 10% を超えたときは `(±1, ±1)`（斜め）を返す。
- 事前条件 / 事後条件: Frame は左右反転済みなので、利用者が自分から見て右へ顔を動かすと dx = +1 になる。
- 例外: `frame_size` の幅・高さが 0 以下なら `ValueError`。
- 担当者: 堀田
- 対応REQ: REQ-003（AC-003-1）

### DES-005: `FaceController.process`（M2）
- シグネチャ:
  ```python
  class FaceController:
      def __init__(self, detector: FaceDetector) -> None
      def process(self, frame: np.ndarray) -> FaceResult
  ```
- 入力 / 出力: `detect` → `select_target` → `judge_direction` をまとめて行い、`FaceResult` を返す。顔がなければ `FaceResult(False, None, (0, 0))`。
- 事前条件 / 事後条件: 状態を持たない（「1秒間連続で未検出」の判定は M3 が行う）。
- 例外: DES-002 と同じ。
- 担当者: 堀田
- 対応REQ: REQ-003（AC-003-1, AC-003-4, AC-003-6 の検出枠）

### DES-006: `load_difficulty`（M3）
- シグネチャ:
  ```python
  def load_difficulty(path: str | Path = "config/difficulty.json") -> dict[Difficulty, DifficultyParams]
  ```
- 入力 / 出力: 3.4節の JSON を読み、3つの難易度すべての `DifficultyParams` を返す。
- 事前条件 / 事後条件: 戻り値は必ず EASY・NORMAL・HARD の3キーを持ち、各値は正の数。
- 例外: ファイルがない、JSON として読めない、キーが足りない、値が正の数でないときは `ConfigError` を送出する。
- 担当者: 渡部
- 対応REQ: REQ-001（AC-001-3）

### DES-007: `GameSession`（生成と状態の読み取り）（M3）
- シグネチャ:
  ```python
  class GameSession:
      def __init__(self, params: DifficultyParams,
                   rng: random.Random | None = None) -> None
      # 読み取り専用プロパティ
      life: int                    # 残りライフ
      score: float                 # 経過時間（秒）。表示は DES-009 で整形
      player: Rect                 # プレイヤーの位置と大きさ
      enemies: list[Rect]          # 画面内の敵（コピーを返す）
      scroll_offset: float         # 背景のスクロール量（ピクセル, 0 以上 FIELD_WIDTH 未満）
      is_invincible: bool          # 無敵時間中か
      player_visible: bool         # 点滅表示で今描くか（無敵時間外は常に True）
      is_face_lost: bool           # 顔未検出で進行を止めているか（警告⑭を出すか）
      is_game_over: bool           # ライフが0か
  ```
- 入力 / 出力: 生成時に `life = INITIAL_LIFE(3)`, `score = 0.0`, 敵なし, `scroll_offset = 0`, プレイヤーは初期位置、無敵でない、`is_face_lost = False`。`rng` はテストで敵の出現位置を固定するために渡す（None なら `random.Random()`）。
- 事前条件 / 事後条件: リトライは新しい GameSession を作ることで行う（ライフ・スコアが初期状態に戻る）。
- 例外: なし。
- 担当者: 渡部
- 対応REQ: REQ-001（AC-001-3）, REQ-004（AC-004-1）, REQ-005（AC-005-2 のリトライ）, REQ-010（AC-010-1）

### DES-008: `GameSession.update`（M3）
- シグネチャ: `def update(self, dt: float, face: FaceResult) -> None`
- 入力 / 出力: 前回の呼び出しからの経過秒数 `dt` と、そのフレームの顔検出結果を受け取り、次の順で状態を進める。
  1. `is_game_over` なら何もしない。
  2. 顔未検出の判定: `face.detected` なら未検出時間を 0 に戻し `is_face_lost = False`。未検出なら未検出時間に dt を足し、`FACE_LOST_SECONDS`(1.0) 以上なら `is_face_lost = True`。
  3. `is_face_lost` なら、ここで終了する（スクロール・敵の出現と移動・衝突判定・スコア加算・無敵時間の減少をすべて止める）。AC-003-3/8
  4. `score += dt`。
  5. `face.detected` のときだけ、プレイヤーを `face.direction × PLAYER_SPEED × FIELD_WIDTH × dt` 動かし、プレイ領域内に収める（はみ出した分は端で止める）。未検出の間（1秒未満）はプレイヤーだけ止まる。
  6. `scroll_offset = (scroll_offset + scroll_speed × FIELD_WIDTH × dt) % FIELD_WIDTH`。
  7. 敵の出現: 出現タイマーに dt を足し、`spawn_interval` 以上になるたびに、x = `FIELD_WIDTH`（右端の外側）、y = `rng.uniform(-ENEMY_SIZE, FIELD_HEIGHT)` に敵を1体追加する（Q-38。敵の一部がプレイ領域の上下の外にはみ出すことがある。プレイヤーがどの高さにいても、重なりうる y の幅が `PLAYER_SIZE + ENEMY_SIZE` で等しくなる）。最初の敵はゲーム開始から `spawn_interval` 秒後に出る。
  8. 敵の移動: 各敵の x を `enemy_speed × FIELD_WIDTH × dt` 減らし、右端 `x + w < 0`（左端から出た）敵を消す。
  9. 無敵時間の残りを dt 減らす。
  10. 衝突判定: 無敵でなく、プレイヤーと重なる敵があれば、ライフを1減らし、無敵時間を `INVINCIBLE_SECONDS`(2.0) にする（1回の更新で減るのは最大1）。接触した敵は消さない。
  11. ライフが0なら `is_game_over = True`。
- 事前条件 / 事後条件: `dt >= 0`。終了確認ダイアログの表示中は M5 が `update` を呼ばない（それにより進行・スコアが止まる）。
- 例外: `dt < 0` なら `ValueError`。
- 担当者: 渡部
- 対応REQ: REQ-003（AC-003-1, AC-003-3, AC-003-5, AC-003-8）, REQ-004（AC-004-2, AC-004-3）, REQ-005（AC-005-1）, REQ-008（AC-008-1）, REQ-009（AC-009-1, AC-009-2）, REQ-010（AC-010-2, AC-010-3）

### DES-009: `format_score`（M3）
- シグネチャ: `def format_score(score: float) -> str`
- 入力 / 出力: 経過秒数を 0.1秒単位に**切り捨てて**、小数1桁の文字列にする（例: `12.37 → "12.3"`, `0 → "0.0"`）。
- 事前条件 / 事後条件: `score >= 0`。
- 例外: `score < 0` なら `ValueError`。
- 担当者: 渡部
- 対応REQ: REQ-010（AC-010-1, AC-010-2, AC-010-4）

### DES-010: `render_field`（M4）
- シグネチャ:
  ```python
  def render_field(session: GameSession) -> np.ndarray
  ```
- 入力 / 出力: 新しい Canvas（BGR, uint8, `(CANVAS_HEIGHT, CANVAS_WIDTH, 3)`）を作り、次をカラーで描いて返す。
  - HUD（上端 `HUD_HEIGHT` の帯）: 左に「LIFE」と残りライフ数の赤い丸（失ったライフは灰色の丸）、右上に「SCORE」と `format_score(session.score)`。文字は ASCII のみ（OpenCV の `putText` は日本語を描けないため）。
  - 背景: 空の色と、`scroll_offset` だけ左にずらして描く地面の模様（繰り返し）。画像ファイルは使わない。
  - プレイヤー: `player_visible` が True のときだけ青い四角で描く。
  - 敵: 紫のひし形で描く。プレイ領域の上下の外にはみ出した部分は描かない（Q-38）。そのため HUD は敵より後に描き、上にはみ出した部分を HUD で上書きする。下にはみ出した部分は Canvas の範囲の外になるので描かれない。
  - カメラ映像は描かない（v0.8 で DES-015 に分離。Q-37）。
- 事前条件 / 事後条件: `session` を変更しない。顔未検出の警告⑭の文字（日本語）は描かない（M5 が重ねて表示する）。
- 例外: なし。
- 担当者: 渡部
- 対応REQ: REQ-004（AC-004-1, AC-004-2, AC-004-3）, REQ-008（AC-008-1）, REQ-009（AC-009-1 のはみ出した部分を描かないこと、敵の表示）, REQ-010（AC-010-2）, REQ-011（AC-011-1）

### DES-015: `render_camera_preview`（M4）
- シグネチャ:
  ```python
  CAMERA_PREVIEW_WIDTH = 200
  CAMERA_PREVIEW_HEIGHT = 150
  def render_camera_preview(camera_frame: np.ndarray,
                            face_box: FaceBox | None) -> np.ndarray
  ```
- 入力 / 出力: `camera_frame` を幅 `CAMERA_PREVIEW_WIDTH`×高さ `CAMERA_PREVIEW_HEIGHT` に縮小した新しい BGR 画像（uint8, `(150, 200, 3)`）を返す。`face_box` が None でなければ、縮小率に合わせて緑の枠を重ねる。M5 がこの画像をゲーム画面の外枠に置く（DES-013）。
- 事前条件 / 事後条件: `camera_frame` を変更しない。
- 例外: `camera_frame` が空でない `(h, w, 3)` の uint8 配列でないとき `ValueError`。
- 担当者: 渡部
- 対応REQ: REQ-003（AC-003-6）

### DES-011: `ScreenFlow`（キー入力による画面遷移）（M5, `app/screen_flow.py`）
- シグネチャ:
  ```python
  class ScreenFlow:
      def __init__(self,
                   params: dict[Difficulty, DifficultyParams],
                   camera_ready: Callable[[], bool],
                   session_factory: Callable[[DifficultyParams], GameSession] = GameSession) -> None
      screen: Screen                           # 現在の画面（初期値 TITLE）
      selected_difficulty: Difficulty | None   # 初期値 None（デフォルト難易度なし）
      menu_index: int                          # ゲームオーバー・終了確認での選択位置
      session: GameSession | None
      def handle_key(self, key: Key) -> None
      def handle_click(self, index: int) -> None
  ```
- 入力 / 出力: 画面ごとに次のように遷移する（5章の表も参照）。GUI に依存しないので単体テストできる。
  - TITLE: ←↑ で前、→↓ で次の難易度を選ぶ（端では止まる）。未選択のときは最初の矢印キーで「かんたん」を選ぶ。Enter は、未選択なら何もしない。選択済みなら `camera_ready()` を呼び、True なら新しい `session` を作って PLAYING、False なら CAMERA_ERROR。
  - PLAYING: Q で CONFIRM_EXIT（`menu_index = 1`＝「いいえ」を初期選択）。
  - CONFIRM_EXIT: 矢印キーで「はい」(0)／「いいえ」(1) を選ぶ。Enter で、はい → TITLE（`session = None`、`selected_difficulty` は None に戻す）、いいえ → PLAYING。
  - GAME_OVER: 矢印キーで「リトライ」(0)／「タイトルに戻る」(1)／「アプリ終了」(2) を選ぶ（初期値 0）。Enter で、リトライ → `camera_ready()` が True なら同じ難易度で新しい `session` を作って PLAYING、False なら CAMERA_ERROR。タイトルに戻る → TITLE。アプリ終了 → EXITED。
  - CAMERA_ERROR / EXITED: キーを無視する。
  - `handle_click(index)`: クリックされた選択肢の番号（0 始まり）を受け取る。AC-001-2・AC-005-2・AC-007-2/3（Q-36）
    - TITLE: 0／1／2 で「かんたん」／「ふつう」／「むずかしい」を選ぶ（`Difficulty` の定義順）。ゲームは開始しない。スタートボタン④のクリックは M5 のウィンドウが `handle_key(Key.ENTER)` として渡す。
    - CONFIRM_EXIT: `menu_index = index` にしてから Enter と同じ決定をする（0＝はい、1＝いいえ）。
    - GAME_OVER: `menu_index = index` にしてから Enter と同じ決定をする（0＝リトライ、1＝タイトルに戻る、2＝アプリ終了）。
    - 範囲外の番号と、PLAYING・CAMERA_ERROR・EXITED では何もしない。
- 事前条件 / 事後条件: PLAYING・CONFIRM_EXIT・GAME_OVER のとき `session` は None でない。
- 例外: なし。
- 担当者: 田村
- 対応REQ: REQ-001（AC-001-1, AC-001-2）, REQ-002（AC-002-1, AC-002-2）, REQ-003（AC-003-7）, REQ-005（AC-005-2）, REQ-007（AC-007-1, AC-007-2, AC-007-3）

### DES-012: `ScreenFlow.tick` / `on_camera_lost` / `close_error`（M5, `app/screen_flow.py`）
- シグネチャ:
  ```python
  def tick(self, dt: float, face: FaceResult) -> None
  def on_camera_lost(self) -> None
  def close_error(self) -> None
  ```
- 入力 / 出力:
  - `tick`: PLAYING のときだけ `session.update(dt, face)` を呼び、その後 `session.is_game_over` なら GAME_OVER にする。CONFIRM_EXIT など他の画面では何もしない（ゲームの進行とスコアが止まる）。
  - `on_camera_lost`: PLAYING または CONFIRM_EXIT のときにカメラ映像が取れなくなったら呼ぶ。CAMERA_ERROR にする。
  - `close_error`: CAMERA_ERROR のとき、エラーダイアログが閉じられたら呼ぶ。EXITED にする。
- 事前条件 / 事後条件: EXITED になったら M5 のウィンドウがアプリを終了する。
- 例外: なし。
- 担当者: 田村
- 対応REQ: REQ-003（AC-003-7）, REQ-005（AC-005-1）, REQ-007（AC-007-1, AC-007-3）, REQ-010（AC-010-3）

### DES-013: `MainWindow`（M5, `app/main_window.py`）
- シグネチャ:
  ```python
  class MainWindow(QMainWindow):
      def __init__(self, flow: ScreenFlow, camera: Camera,
                   controller: FaceController) -> None
      loop_count: int        # ゲーム中にループを実行した回数（NFR-001 の測定用）
      play_seconds: float    # ゲーム中の経過実時間（NFR-001 の測定用）
  ```
- 入力 / 出力:
  - キー入力: `keyPressEvent` で Qt のキー（矢印・Enter/Return・Q）を `Key` に変換して `flow.handle_key` に渡す。それ以外のキーは無視する。
  - 表示のしかた（Q-37）: ウィンドウはフルスクリーンで表示する（`showFullScreen()`）。各画面はフルスクリーンの中央に置き、ゲーム画面（Canvas、800×490）は拡大・縮小しない。プレイ中・終了確認中は、`render_camera_preview` の画像を、ゲーム画面の右側の外枠に、ゲーム画面から 16px 離し、下端をゲーム画面の下端にそろえて置く（1280×720 でも 800 + 16 + 200 = 1016px で収まる）。警告⑭と終了確認ダイアログはゲーム画面の上に重ね、カメラ映像には重ねない。
  - マウス入力（Q-36）: 難易度ボタン②、ゲームオーバーの選択肢⑳、終了確認の「はい」㉔「いいえ」㉕が左クリックされたら、その選択肢の番号を `flow.handle_click` に渡す。スタートボタン④が左クリックされたら `flow.handle_key(Key.ENTER)` を渡す。左ボタン以外のクリックと、選択肢以外の場所のクリックは無視する。ゲーム画面の上に重ねる部品のうち、終了確認ダイアログだけはクリックを受け取れるようにする（警告⑭などはクリックを通す）。
  - メインループ: `QTimer`（間隔 0〜16ms）で毎回次を行う。
    1. 前回からの実時間 dt を `time.perf_counter()` で求める（上限 0.1秒。9章）。PLAYING に入った直後の1回目は dt = 0 とする。
    2. 画面が PLAYING または CONFIRM_EXIT なら `camera.read()`。None なら `flow.on_camera_lost()`。取れたら `controller.process(frame)` で FaceResult を得る。
    3. `flow.tick(dt, face)`。
    4. 画面に応じて表示する。PLAYING / CONFIRM_EXIT: `render_field(session)` の結果を QImage にしてゲーム画面として表示し、`render_camera_preview(frame, face.box)` の結果を外枠に表示する。`session.is_face_lost` なら警告⑭「顔が検出されていません」を重ね、CONFIRM_EXIT ならその上に終了確認ダイアログ（㉓㉔㉕）を重ねる。TITLE: ①〜⑤。GAME_OVER: ⑱⑲⑳。日本語の文字は Qt（QLabel / QPainter）で描く。
    5. CAMERA_ERROR になったら `QMessageBox` でエラーを表示し、閉じたら `flow.close_error()`。EXITED になったら `camera.release()` してウィンドウを閉じる。
- 事前条件 / 事後条件: ウィンドウを閉じる（×ボタン）ときも `camera.release()` を呼ぶ。
- 例外: 送出しない。
- 担当者: 田村
- 対応REQ: REQ-001（AC-001-1, AC-001-2）, REQ-002（AC-002-1 のスタートボタンのクリック）, REQ-003（AC-003-3 の警告, AC-003-6 のフルスクリーン表示と外枠への配置, AC-003-7）, REQ-005（AC-005-1, AC-005-2）, REQ-007（AC-007-1〜3）, REQ-010（AC-010-4）, NFR-001

### DES-014: `main`（M5, `main.py`）
- シグネチャ: `def main(argv: list[str] | None = None) -> int`
- 入力 / 出力: `load_difficulty()`・`FaceDetector()`・`Camera()`・`ScreenFlow`・`MainWindow` を作り、`window.showFullScreen()` でフルスクリーン表示して（Q-37）Qt のイベントループを回す。戻り値は終了コード（正常 0、起動時エラー 1）。
  - 引数 `--measure-fps` を付けたときだけ、終了時に `loop_count / play_seconds` を標準出力に表示する（NFR-001 の測定方法「ゲームループの実行回数を経過秒数で割る」のため）。
  - `camera_ready` には「`camera.open()` が True かつ `camera.read()` が None でない」を返す関数を渡す。
- 事前条件 / 事後条件: なし。
- 例外: `ConfigError`・`FaceDetectorError` は捕まえて、内容を標準エラー出力に表示し 1 を返す。
- 担当者: 田村
- 対応REQ: REQ-001（AC-001-3 の設定読み込み）, REQ-003（AC-003-6 のフルスクリーン表示, AC-003-7）, NFR-001

## 5. 画面の状態遷移
| 現在の状態 | イベント | 次の状態 | 備考 |
|------------|----------|----------|------|
| TITLE（画面1） | 矢印キー | TITLE | 難易度の選択を変える（未選択なら「かんたん」を選ぶ）。AC-001-2 |
| TITLE | 難易度ボタンをクリック | TITLE | クリックした難易度を選ぶ。AC-001-2 |
| TITLE | Enter（未選択） | TITLE | 何もしない。AC-002-2 |
| TITLE | Enter またはスタートボタンのクリック（選択済み・カメラ取得できる） | PLAYING | 新しい GameSession。スタートボタンのクリックは Enter として渡す。AC-002-1 |
| TITLE | Enter（選択済み・カメラ取得できない） | CAMERA_ERROR | AC-003-7 |
| PLAYING（画面2） | 毎フレーム（顔あり／1秒未満の未検出） | PLAYING | ゲームが進む |
| PLAYING | 顔が1秒間連続で未検出 | PLAYING（is_face_lost） | 警告⑭を表示し進行を止める。画面は PLAYING のまま。AC-003-3 |
| PLAYING（is_face_lost） | 顔を再検出 | PLAYING | 警告を消し自動で再開。AC-003-8 |
| PLAYING | Q キー | CONFIRM_EXIT | 進行を止める。AC-007-1 |
| PLAYING | ライフが0 | GAME_OVER | AC-005-1 |
| PLAYING | カメラ映像が取れなくなった | CAMERA_ERROR | AC-003-7 |
| CONFIRM_EXIT（画面5） | 矢印キー | CONFIRM_EXIT | はい／いいえを選ぶ |
| CONFIRM_EXIT | Enter（はい） | TITLE | AC-007-2 |
| CONFIRM_EXIT | Enter（いいえ） | PLAYING | 表示前の状態から続ける。顔未検出の停止中なら停止したまま。AC-007-3 |
| CONFIRM_EXIT | 「はい」／「いいえ」をクリック | TITLE／PLAYING | それぞれ Enter（はい）／Enter（いいえ）と同じ。AC-007-2/3 |
| CONFIRM_EXIT | カメラ映像が取れなくなった | CAMERA_ERROR | AC-003-7 |
| GAME_OVER（画面4） | 矢印キー | GAME_OVER | リトライ／タイトルに戻る／アプリ終了を選ぶ |
| GAME_OVER | Enter（リトライ・カメラ取得できる） | PLAYING | 同じ難易度で新しい GameSession。AC-005-2 |
| GAME_OVER | Enter（リトライ・カメラ取得できない） | CAMERA_ERROR | AC-003-7 |
| GAME_OVER | Enter（タイトルに戻る） | TITLE | AC-005-2 |
| GAME_OVER | Enter（アプリ終了） | EXITED | AC-005-2 |
| GAME_OVER | 選択肢をクリック | PLAYING／CAMERA_ERROR／TITLE／EXITED | クリックした選択肢で Enter と同じ遷移をする。AC-005-2 |
| CAMERA_ERROR（4.6節） | エラーダイアログを閉じる | EXITED | AC-003-7 |
| EXITED | — | — | カメラを解放してアプリを終了する |

## 6. エラー処理の方針
- **カメラ（利用者の環境の問題）**: M1 は例外を出さず None / False で知らせる。M5 がそれを受けて CAMERA_ERROR に遷移し、エラーダイアログを出して、閉じたらアプリを終了する（AC-003-7）。開始時・リトライ時・プレイ中（終了確認の表示中を含む）のいずれも同じ扱いにする。
- **顔が検出されない**: エラーではなく通常の状態として扱う（FaceResult.detected = False）。停止・再開は M3 が判定する（AC-003-3/8）。
- **起動時の設定・モデルの問題（開発・配布の問題）**: `difficulty.json` が読めない／値が不正なら `ConfigError`、Haar Cascade の XML が読めないなら `FaceDetectorError` を送出し、`main` が標準エラー出力に内容を表示して終了コード 1 で終わる。要求仕様書にない画面は作らない。
- **プログラムの誤用**（負の dt、形式の違う画像など）: `ValueError` を送出する。捕まえずにテストで検出する。
- 例外クラス `ConfigError` は M3、`FaceDetectorError` は M2 で定義する。

## 7. テスト方針
- **フレームワークと置き場所**: `unittest`（標準ライブラリ）。テストは `tests/` に置き、`python -m unittest discover -s tests -v` で実行する。テスト関数名と docstring に REQ の ID を含める（例: `test_req_003_ac_003_4_largest_face_selected`）。
- **検証の担当**: 各メンバーが担当モジュールの単体テストを受け持つ。堀田が AC-003-2 のテスト画像と正解データの準備・検証を取りまとめ、田村が全モジュールの結合と手動テスト結果の取りまとめを担当する。NFR-001 の測定は全員が自分のPCで行う。
- **単体テスト（自動）**:
  - M1: 実カメラに依存するため自動テストは「開いていないときに `read()` が None」「`release()` を2回呼んでもエラーにならない」程度とし、左右反転は関数を分けて NumPy 配列で確かめる。
  - M2: `select_target`・`judge_direction` は合成した FaceBox で境界値（ずれがちょうど10%・10%を少し超える・両軸）を確かめる。`detect` はテスト画像で AC-003-2 を確かめる（下記）。
  - M3: `GameSession` に `rng=random.Random(固定シード)` と任意の dt・FaceResult を与え、ライフ・スコア・無敵時間・敵の出現（出現位置 y が `-ENEMY_SIZE` 以上 `FIELD_HEIGHT` 以下）と消滅・画面端での停止・1秒未検出での停止と再開を確かめる。カメラも GUI も不要。
  - M4: `render_field` の戻り値の shape・dtype と、決めた位置の画素の色（プレイヤー・敵・点滅中の非表示・上下にはみ出した敵が HUD に描かれないこと）を確かめる。`render_camera_preview` の戻り値の shape・dtype と検出枠の位置、入力を変更しないことを確かめる。
  - M5: `ScreenFlow` に偽の `camera_ready`（True / False を返す関数）と偽の `session_factory` を渡し、5章の表のすべての行を確かめる。`MainWindow` は自動テストしない。
- **テスト画像と正解の決め方（AC-003-2）**:
  - 顔画像20枚を `data/test_images/faces/` に、`bright_near_01.png` のように条件が分かる名前で置く。
  - 正解は同じフォルダの `answers.json` に、画像ごとの「操作対象の顔の中心座標」`{"bright_near_01.png": [x, y], ...}` として、画像を撮った人が目で見て記録する。
  - `FaceController.process` が返す `box` がその点を囲んでいれば成功とし、20枚中16枚以上で合格とする。
  - 画像はメンバー3人（堀田・渡部・田村）が分担して自分の顔を撮る（Q-35）。正解の座標は、その画像を撮った人が記録する。
  - 画像（`data/test_images/faces/` の PNG・JPEG）はリポジトリに入れず `.gitignore` で除外し、チーム内だけで共有する。`answers.json` はリポジトリに入れる。
  - 画像がない環境では `unittest.skipUnless` でこのテストを飛ばし、スキップしたことが結果に出るようにする。
- **手動で確認すること**（tasks.md の手動テスト項目にする。Windows・macOS の両方で行う）:
  - AC-003-1（実カメラで中央・上下左右を5回中5回）、AC-003-3/8（顔を隠して1秒後に警告と停止、戻して再開）、AC-003-6（フルスクリーン表示で、カメラ映像と検出枠がゲーム画面の外枠に重ならずに表示される）、AC-003-7（カメラなし・アクセス拒否・プレイ中にカメラを抜く）、AC-004-3（点滅）、REQ-011（カラー表示）、画面1・2・4・5のキー操作とマウス操作（Q-36）、NFR-001（`--measure-fps` で1分間、全員のPCで15fps以上）。

## 8. 要求との対応表
| REQ / NFR | DES | 備考 |
|-----------|-----|------|
| REQ-001 AC-001-1 | DES-011, DES-013 | 難易度3つの表示は DES-013 |
| REQ-001 AC-001-2 | DES-011, DES-013 | 選択状態は DES-011（`handle_key`・`handle_click`）、ハイライト表示とクリックの受け取りは DES-013 |
| REQ-001 AC-001-3 | DES-006, DES-007, DES-008, DES-014 | 値は 3.4節の JSON |
| REQ-002 AC-002-1 | DES-001, DES-011, DES-013, DES-014 | カメラ取得の判定は DES-014 の `camera_ready`。スタートボタンのクリックは DES-013 |
| REQ-002 AC-002-2 | DES-011 | |
| REQ-003 AC-003-1 | DES-004, DES-005, DES-008 | |
| REQ-003 AC-003-2 | DES-002, DES-003, DES-005 | テスト画像はリポジトリ外（Q-35） |
| REQ-003 AC-003-3 | DES-008, DES-013 | 判定は DES-008、警告表示は DES-013 |
| REQ-003 AC-003-4 | DES-003 | |
| REQ-003 AC-003-5 | DES-008 | |
| REQ-003 AC-003-6 | DES-001, DES-005, DES-013, DES-014, DES-015 | 停止中もループでカメラを読み続ける。映像は DES-015 で描き、DES-013 が外枠に置く |
| REQ-003 AC-003-7 | DES-001, DES-011, DES-012, DES-013, DES-014 | |
| REQ-003 AC-003-8 | DES-008 | |
| REQ-004 AC-004-1 | DES-007, DES-010 | |
| REQ-004 AC-004-2 | DES-008, DES-010 | |
| REQ-004 AC-004-3 | DES-008, DES-010 | `player_visible` で点滅 |
| REQ-005 AC-005-1 | DES-008, DES-012, DES-013 | |
| REQ-005 AC-005-2 | DES-007, DES-011, DES-013 | リトライは新しい GameSession。クリックの受け取りは DES-013 |
| REQ-006 | — | v0.6 で削除（欠番） |
| REQ-007 AC-007-1 | DES-011, DES-012, DES-013 | |
| REQ-007 AC-007-2 | DES-011, DES-013 | クリックの受け取りは DES-013 |
| REQ-007 AC-007-3 | DES-011, DES-012, DES-013 | 顔未検出の停止状態は GameSession に残る。クリックの受け取りは DES-013 |
| REQ-008 AC-008-1 | DES-008, DES-010 | |
| REQ-009 AC-009-1 | DES-008, DES-010 | 出現位置は `rng`（上下にはみ出す範囲を含む）。はみ出した部分を描かないのは DES-010 |
| REQ-009 AC-009-2 | DES-008 | |
| REQ-010 AC-010-1 | DES-007, DES-009 | |
| REQ-010 AC-010-2 | DES-008, DES-009, DES-010 | |
| REQ-010 AC-010-3 | DES-008, DES-012 | 顔未検出は DES-008、終了確認中は DES-012 が update を呼ばない |
| REQ-010 AC-010-4 | DES-009, DES-013 | |
| REQ-011 AC-011-1 | DES-010 | |
| NFR-001 | DES-002, DES-013, DES-014 | 測定は `--measure-fps` |

## 9. 設計判断の記録
| 論点 | 採用案 | 却下案 | 理由 |
|------|--------|--------|------|
| モジュールの分け方 | 5つ（カメラ／顔検出・方向判定／ゲームロジック／描画／画面遷移・本体） | 3つ（認識／ゲーム／GUI） | 画像認識とゲームと GUI を分け、GUI なしで単体テストできる部分を増やすため。3人には 2・2・1 の組で割り当てられる |
| GUI ライブラリ | PyQt5 | OpenCV の `imshow` / `waitKey` のみ | OpenCV の `putText` は日本語（「かんたん」など）を描けない。`waitKeyEx` の矢印キーのコードが Windows と macOS で異なる |
| 文字の描き分け | ゲーム画面の HUD（LIFE・SCORE と数字）は M4 が ASCII で描き、日本語（メニュー・警告・ダイアログ）は M5 が Qt で描く | すべて Qt で描く／日本語フォントを画像に描く | M4 を NumPy 画像を返す純粋な関数にしてテストしやすくするため。画面スケッチの HUD も ASCII 表記 |
| 時間の扱い | `update(dt, face)` に経過時間を渡す | GameSession の中で現在時刻を読む | テストで時間を自由に進められるようにするため |
| dt の上限 | 0.1秒 | 上限なし | ウィンドウ移動などでループが止まったとき、敵がプレイヤーをすり抜けたり一度に大きく進んだりしないため。15fps 以上なら dt は約0.067秒以下なので通常は影響しない |
| カメラ画像の向き | M1 で左右反転してから渡す | 反転しない | 利用者が自分から見て右に顔を動かすとキャラクターが右に動くようにするため。判定と表示で同じ画像を使う |
| 顔未検出の時間の数え方 | M3 が dt を積算して判定 | M2 がフレーム数で判定 | フレームレートが変わっても「1秒」を守るため。M2 を状態なしにできる |
| 終了確認中の停止 | M5 が `update` を呼ばない | GameSession に「一時停止」フラグを持たせる | GameSession に中断のような機能を持たせない（Q-27）。停止の理由が画面遷移なので M5 の責務とする |
| 速度の単位 | 縦方向の移動も「画面幅（FIELD_WIDTH）/秒」で計算 | 縦は画面高さ基準 | 要求仕様書の単位が「画面幅/秒」のみのため |
| 斜め移動 | 両軸とも 10% を超えたら両方向に同時に動く（各軸 0.5 画面幅/秒） | 大きくずれた軸だけ動く | AC-003-1 は「ずれが10%を超えた方向へ」移動するとしており、両軸を独立に判定するのが素直なため |
| 衝突判定 | 軸に平行な四角形どうしの重なり | 形どおり（ひし形）の判定 | 簡単でテストしやすいため |
| カメラ映像の置き場所（Q-37） | フルスクリーンにして、拡大しないゲーム画面の外枠に置く。映像は M4 が別の画像として描き、M5 が配置する | Canvas を 1000×490 などに広げて右側の帯に描く | チームの判断（CR-002）。Canvas とプレイ領域の定数を変えずに済み、M3 と速度の基準に影響しない |
| 敵の出現位置 y の範囲（Q-38） | `-ENEMY_SIZE` 以上 `FIELD_HEIGHT` 以下の一様乱数 | 0〜`FIELD_HEIGHT - ENEMY_SIZE`（v0.7 まで）／一定の割合で上端・下端ぴったりに出す | どの高さでもプレイヤーと重なりうる y の幅が 88px で等しくなり、上下の端の安全地帯がなくなる（CR-003）。はみ出した部分は HUD の上書きと Canvas の範囲で自然に描かれない |

## 10. 変更履歴
| バージョン | 日付 | 変更内容 |
|------------|------|----------|
| v0.1 | | 初版 |
| v0.2 | 2026-12-01 | requirements.md v1.0 をもとに、5つのモジュール（M1〜M5）、データ構造、公開インタフェース DES-001〜014、画面の状態遷移、エラー処理とテストの方針、要求との対応表、設計判断を記入。担当者は空欄 |
| v0.3 | 2026-12-01 | M1・M2を堀田、M3・M4を渡部、M5を田村に割り当て、公開インタフェース・結合・検証の担当を明記 |
| v0.4 | 2026-12-01 | requirements.md v1.1（Q-35）に合わせ、7章のテスト画像の撮影者・置き場所（リポジトリ外、`answers.json` のみリポジトリに入れる）と8章の対応表を更新 |
| v0.5 | 2026-12-07 | T-007 の測定結果をもとに DES-002 を変更。検出前に CLAHE でコントラストを補正し、検出パラメータの既定値を `min_neighbors=3`・`min_size=(60, 60)` に決めて追記 |
| v0.6 | 2026-12-07 | T-006 で bright_near_05 を別カットに差し替えた20枚で再測定し、DES-002 の測定結果を 16/20、CLAHE なしの最高を 15/20 に更新（パラメータは変更なし） |
| v0.7 | 2026-12-13 | requirements.md v1.2（CR-001、Q-36）に合わせ、マウス操作を追加。DES-011 に `handle_click` を追加し、DES-013 にマウス入力の扱いを追記。5章の状態遷移表にクリックの行を追加し、7章の手動確認にマウス操作を、8章の対応表にクリックの受け取り（DES-013）を追加 |
| v0.8 | 2026-12-13 | requirements.md v1.3（CR-002・CR-003、Q-37・Q-38）に合わせて変更。DES-010 の `render_field` からカメラ映像の描画と引数 `camera_frame`・`face_box` を外し、DES-015 `render_camera_preview` を追加。DES-013・DES-014 にフルスクリーン表示とゲーム画面の外枠へのカメラ映像の配置を追記。DES-008 手順7の敵の出現位置 y を `-ENEMY_SIZE`〜`FIELD_HEIGHT` に変更し、DES-010 にはみ出した敵を描かないことを追記。2章・7章・8章・9章を更新 |
