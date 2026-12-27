package fork.voxel;

import com.mojang.logging.LogUtils;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import org.bukkit.configuration.InvalidConfigurationException;
import org.bukkit.configuration.file.YamlConfiguration;
import org.slf4j.Logger;

/** voxel.yml in the server folder. Written with its defaults when missing, never changed afterwards. */
public record VoxelConfig(int generationThreads, boolean gpuTerrain, int gpuDevice, int genbarSeconds) {
    private static final Logger LOGGER = LogUtils.getLogger();
    private static final Path FILE = Path.of("voxel.yml");
    private static final String DEFAULTS = """
        # Voxelの設定。変更後は /voxel reload で反映されます（gpu.device だけは再起動が必要）。

        generation:
          # チャンク生成に使うスレッド数。auto でCPUのコア数から自動で決めます（コア数の4分の3）。
          # 同じマシンでゲームも動かして重いときは、数字を指定して減らしてください。
          # paper-global.yml の worker-threads より、こちらが優先されます。
          threads: auto

        gpu:
          # 地形生成にGPUを使うか。使えるGPUがないときは、自動でCPU生成になります。
          # /voxel feature terrain on|off での切り替えは一時的で、再起動か reload でこの値に戻ります。
          terrain: true
          # 使うGPUの番号。0が最初のGPUです。
          device: 0

        genbar:
          # /voxel genbar の表示を更新する間隔（秒）。
          interval-seconds: 1
        """;

    private static volatile VoxelConfig current = loadAtStartup();

    public static VoxelConfig current() {
        return current;
    }

    /** Throws and keeps the current settings when the file cannot be read. */
    static void reload() throws IOException, InvalidConfigurationException {
        current = load();
    }

    private static VoxelConfig loadAtStartup() {
        try {
            return load();
        } catch (IOException | InvalidConfigurationException e) {
            LOGGER.error("[Voxel] could not read voxel.yml, using the defaults", e);
            return parse(new YamlConfiguration());
        }
    }

    private static VoxelConfig load() throws IOException, InvalidConfigurationException {
        if (Files.notExists(FILE)) {
            Files.writeString(FILE, DEFAULTS);
        }
        YamlConfiguration yaml = new YamlConfiguration();
        yaml.loadFromString(Files.readString(FILE));
        return parse(yaml);
    }

    private static VoxelConfig parse(final YamlConfiguration yaml) {
        boolean auto = "auto".equalsIgnoreCase(yaml.getString("generation.threads", "auto"));
        Object terrain = yaml.get("gpu.terrain", true);
        if (!(terrain instanceof Boolean)) {
            LOGGER.warn("[Voxel] voxel.yml: gpu.terrain must be true or false, not '{}'; using true", terrain);
        }
        return new VoxelConfig(
            auto ? autoThreads() : number(yaml, "generation.threads", 1, autoThreads()),
            !Boolean.FALSE.equals(terrain),
            number(yaml, "gpu.device", 0, 0),
            number(yaml, "genbar.interval-seconds", 1, 1)
        );
    }

    private static int number(final YamlConfiguration yaml, final String key, final int min, final int fallback) {
        Object value = yaml.get(key, fallback);
        if (value instanceof Integer number && number >= min) {
            return number;
        }
        LOGGER.warn("[Voxel] voxel.yml: {} must be a whole number of at least {}, not '{}'; using {}", key, min, value, fallback);
        return fallback;
    }

    /** Leaves a quarter of the cores to the main thread, networking and garbage collection. */
    private static int autoThreads() {
        // shortcut: only tried on 8 cores, revisit when a machine with many more cores is limited by its heap or GPU.
        return Math.max(1, Runtime.getRuntime().availableProcessors() * 3 / 4);
    }
}
