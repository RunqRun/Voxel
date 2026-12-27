# Voxel

Voxel is a Minecraft server that hands the heavy math of terrain generation to the GPU. It is a fork of [Paper](https://github.com/PaperMC/Paper) 26.2 that aims to create new chunks faster while keeping worlds almost identical to Paper's.

```mermaid
%%{init: {"themeVariables": {"xyChart": {"plotColorPalette": "#1f883d"}}}}%%
xychart-beta
    title "Chunk generation speed (chunks per second, higher is faster)"
    x-axis ["Paper", "Voxel"]
    y-axis "Chunks per second" 0 --> 400
    bar [136, 367]
```

Measured on a MacBook Air (M2, 8 cores) with 6 generation threads for both servers, generating places nobody had visited yet. Voxel was about 2.7 times as fast. This machine has no fan, so heat makes the numbers vary, and some Voxel runs dropped to around 330.

The GPU is not the only reason for the difference. Much of the work that stayed on the CPU was trimmed as well. Both parts are explained below.

## Why the GPU?

Minecraft terrain is made from a number called density. Every point in space has one: positive means stone, negative means air or water. Mountains and caves are simply where that number crosses zero.

Density itself is dozens of layers of noise, from coarse to fine, added together. One Overworld chunk is 16×16×384, or 98,304 blocks, and each of them has to be decided. That adds up to a lot of math.

Almost none of it has to wait for the answer of a neighboring block, though. It is the same formula solved over and over with different coordinates, which is exactly the kind of work a GPU does best.

## How a chunk is made

```mermaid
flowchart TD
    A["Choose the biomes"] --> B["Prepare<br/>noise coordinates, aquifer layout, list of nearby structures"]
    B --> C["corners<br/>compute density at the grid corners"]
    C --> D["blocks<br/>turn every block into stone, water, lava, air or an ore vein"]
    D --> F["surface<br/>finish the surface: grass, sand, snow, deepslate, bedrock"]
    F --> G["carve<br/>dig caves and canyons"]
    G --> E["Pack the result into the chunk"]
    E --> H["Place ores, trees, flowers and more"]
    H --> I["Compute light, done"]

    classDef gpu fill:#1f883d,stroke:#116329,color:#ffffff
    classDef cpu fill:#ddf4ff,stroke:#54aeff,color:#0a3069
    class C,D,F,G gpu
    class A,B,E,H,I cpu
```

Green steps run on the GPU, blue steps on the CPU. Each chunk makes only one round trip to the GPU. With many small trips, the waiting would take longer than the math.

## What the GPU does

### 1. Translate the terrain formula into a GPU program

The terrain formula is not fixed. It changes with the world settings and data packs. So Voxel walks through the formula the server holds (a tree of `DensityFunction` objects) and writes an OpenCL program that does the same math. The program is compiled once per world and then reused.

If the formula contains something Voxel does not know, it does not guess. That world is generated on the CPU, as before.

### 2. Compute the corners, then fill in between

Computing noise for every block would be wasteful even on a GPU. Minecraft already computes it only at the corners of a grid of cells 4 wide, 8 high and 4 deep, and blends smoothly in between. Voxel does the same.

![Cross-section: density is computed at the grid corners and interpolated in between; positive becomes stone, negative becomes water or air](docs/density.svg)

The figure is an example that shows the idea, not a slice of a real world.

An Overworld chunk has 5×49×5 = 1,225 corners. `corners` computes the heavy noise there, and `blocks` fills in the 98,304 blocks between them.

### 3. Settle aquifers and ore veins on the spot

While deciding between stone and air, `blocks` also takes care of three more things.

- **Aquifers and lava pools**: Markers for water sources are scattered underground, and each block looks up the 4 nearest ones. Where waters of different levels would meet, a wall is built between them.
- **Large ore veins**: These are the huge copper and iron veins. The GPU reproduces the random numbers of the CPU version, so the veins appear in the same places.
- **Terrain around structures**: Ground is raised under villages and hollowed out around ancient cities. The CPU sends a list of the nearby structure parts, and each block adds up their influence.

### 4. Finish the surface

`surface` walks down each column and replaces stone with grass, sand, snow, deepslate and so on. Rules such as "sand in deserts" or "bare stone on steep snowy mountains" also depend on the world settings, so they are translated into a GPU program just like the terrain formula.

### 5. Dig caves and canyons

Many caves come from the density formula, but the winding tunnels and the canyons are dug afterwards. Each one is a chain of ellipsoids, and every link depends on the random numbers before it, so that walk cannot be split up. It stays on the CPU, which only writes down the list of ellipsoids while the GPU is still busy with the terrain.

`carve` then goes through that list for all 256 columns at once. It digs the blocks inside, fills them with water or lava where the aquifers say so, and puts grass back where a cave breaks through the surface.

In the Nether, in the End, and in chunks near eroded badlands or frozen oceans, steps 4 and 5 run on the CPU.

### 6. Hand back the result

The GPU returns numbers that stand for "stone", "water", "copper ore" and so on, one byte per block. All the CPU has to do is pack them into the chunk format.

### Staying accurate far from the origin

The GPU computes with `float`, which has fewer digits than the CPU version. Used naively, the fine part of the coordinates would be lost tens of thousands of blocks from the origin, and the terrain would turn jagged.

So the CPU first splits each coordinate, in high-precision `double`, into which cell it is in (an integer) and where inside that cell it is (a fraction from 0 to 1). The GPU only ever sees small numbers, so accuracy holds up far away.

## What was trimmed on the CPU

Once the terrain had moved to the GPU, the remaining work stood out. Most changes target places that computed the same answer again and again.

| Step | Change |
|---|---|
| Biome lookup | Underground, often only the depth changes, so lookups with the same climate reuse the result |
| Surface (when it runs on the CPU) | Rules that can never apply in the chunk are dropped first. Deep underground is handled in whole 16×16×16 sections |
| Surface height estimate | Results computed by neighboring chunks are shared |
| Ores | An ore blob is made of overlapping spheres, so blocks that were already checked are skipped |
| Geodes | Noise is not computed for blocks far from the shell |

Computing light and shaping trees are unchanged.

## Is the terrain the same as Paper's?

Almost, but not exactly. Because `float` and `double` differ slightly, a block right on the edge between stone and air very rarely flips. Compared with Paper on the same seed:

| Compared | Difference |
|---|---|
| Terrain only (seed 12345, about 25 million blocks) | 1 block |
| Biomes | None |
| Including ores and trees | 0.014–0.020% |

The third row looks large, but the GPU does not seem to be the cause. Ores and trees reach into neighboring chunks, so the result changes slightly with the order in which chunks are generated. Two runs of Paper itself differed by about 0.020%.

## Usage

### Requirements

- Java 25
- A GPU that supports OpenCL. Voxel runs without one, but then terrain is generated on the CPU

Voxel has only been tested on a Mac with an Apple M2. Libraries for Linux and Windows (both 64-bit x86) are included but untested. On Intel Macs the GPU cannot be used.

### Build

There is no prebuilt jar yet, so build it yourself.

```bash
git clone https://github.com/RunqRun/voxel.git
cd voxel
./gradlew applyAllPatches
./gradlew createPaperclipJar
```

This creates `fork-server/build/libs/fork-paperclip-26.2.local-SNAPSHOT.jar`.

### Run

Put the jar in an empty folder as `server.jar` and start it the same way as Paper.

```bash
java -Xmx6G --enable-native-access=ALL-UNNAMED -jar server.jar nogui
```

The first start creates `eula.txt` and stops. Read the [Minecraft EULA](https://aka.ms/MinecraftEULA), and if you agree, change the file to `eula=true` and start again. The GPU is in use if a line like `[Voxel GPU] using GPU 0 of 1: Apple M2` appears in the log when the first chunks are generated.

### Configuration

The first start creates `voxel.yml`.

```yaml
generation:
  threads: auto        # generation threads; auto uses three quarters of the CPU cores
gpu:
  terrain: true        # generate terrain on the GPU
  device: 0            # which GPU to use
genbar:
  interval-seconds: 1  # how often the generation speed bar updates
```

After editing, `/voxel reload` applies everything except `gpu.device`, which needs a restart. The thread count here is used instead of `worker-threads` in `paper-global.yml`.

If you also play on the same machine and it feels slow, try a smaller `threads` value.

### Commands

| Command | What it does |
|---|---|
| `/voxel genbar` | Show the current generation speed in a bar on screen (run it again to hide it) |
| `/voxel feature terrain on` / `off` | Switch between GPU and CPU temporarily |
| `/voxel reload` | Reload `voxel.yml` |

The permission is `bukkit.command.voxel`.

## Good to know

- Only the generation of new chunks gets faster. Loading existing chunks, mobs and redstone are unchanged.
- Chunks on the border where worlds from older versions are blended with new terrain are generated on the CPU.
- Data packs that add their own terrain have not been tested yet.
- This is an experimental project. Always make a backup before using it on a world you care about.

## Reading the code

Paper's own code is not included. This repository holds only the changes, as patches.

| Location | Contents |
|---|---|
| [`GpuDensity.java`](fork-server/src/main/java/net/minecraft/world/level/levelgen/GpuDensity.java) | The core of the GPU work: translating the formula, talking to the GPU, writing the result |
| [`GpuSurface.java`](fork-server/src/main/java/net/minecraft/world/level/levelgen/GpuSurface.java) | Translates the surface rules into a GPU program |
| [`GpuCarvers.java`](fork-server/src/main/java/net/minecraft/world/level/levelgen/GpuCarvers.java) | Digs caves and canyons on the GPU |
| [`UndergroundSurface.java`](fork-server/src/main/java/net/minecraft/world/level/levelgen/UndergroundSurface.java) | Finishes deep underground sections in bulk on the CPU |
| [`fork/voxel/`](fork-server/src/main/java/fork/voxel) | `voxel.yml` and the `/voxel` command |
| [`minecraft-patches/`](fork-server/minecraft-patches/sources) | Changes to Minecraft |
| [`paper-patches/`](fork-server/paper-patches/files) | Changes to Paper |

After changing the GPU math, start the server with `-Dvoxel.gpu.verify=true` to check it. Every chunk is then also built on the CPU, and the number of mismatching blocks is logged every 10 million blocks. Generation is slower in this mode.

## What's next

Terrain generation is only the start. Other server work should suit the GPU too, and the plan is to move more of it over, step by step.
