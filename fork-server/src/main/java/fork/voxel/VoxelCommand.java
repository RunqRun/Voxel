package fork.voxel;

import ca.spottedleaf.moonrise.common.util.MoonriseCommon;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;
import java.util.concurrent.atomic.LongAdder;
import net.kyori.adventure.bossbar.BossBar;
import net.kyori.adventure.text.Component;
import net.kyori.adventure.text.format.NamedTextColor;
import net.minecraft.world.level.levelgen.GpuDensity;
import org.bukkit.command.Command;
import org.bukkit.command.CommandSender;
import org.bukkit.entity.Player;

/** /voxel genbar, /voxel feature terrain [on|off], /voxel reload. Main thread only, except GENERATED. */
public final class VoxelCommand extends Command {
    /** Newly generated chunks of all worlds. Chunks loaded from disk do not count. */
    public static final LongAdder GENERATED = new LongAdder();

    private static final String USAGE = "/voxel <genbar | feature terrain [on|off] | reload>";
    private static final BossBar BAR = BossBar.bossBar(Component.empty(), 0.0F, BossBar.Color.BLUE, BossBar.Overlay.PROGRESS);
    private static final Set<Player> VIEWERS = new HashSet<>();
    private static long lastTime;
    private static long lastCount;
    private static double peak = 1.0;

    public VoxelCommand() {
        super("voxel");
        this.description = "Voxel GPU server features";
        this.usageMessage = USAGE;
        this.setPermission("bukkit.command.voxel");
    }

    @Override
    public boolean execute(final CommandSender sender, final String label, final String[] args) {
        if (!this.testPermission(sender)) {
            return true;
        }
        if (args.length == 1 && args[0].equalsIgnoreCase("genbar")) {
            toggleBar(sender);
        } else if (args.length == 1 && args[0].equalsIgnoreCase("reload")) {
            reload(sender);
        } else if (args.length >= 2 && args.length <= 3 && args[0].equalsIgnoreCase("feature") && args[1].equalsIgnoreCase("terrain")) {
            terrain(sender, args.length == 3 ? args[2].toLowerCase(Locale.ROOT) : "");
        } else {
            sender.sendMessage(Component.text("使い方: " + USAGE, NamedTextColor.RED));
        }
        return true;
    }

    @Override
    public List<String> tabComplete(final CommandSender sender, final String alias, final String[] args) {
        List<String> options = switch (args.length) {
            case 1 -> List.of("genbar", "feature", "reload");
            case 2 -> args[0].equalsIgnoreCase("feature") ? List.of("terrain") : List.of();
            case 3 -> args[0].equalsIgnoreCase("feature") && args[1].equalsIgnoreCase("terrain") ? List.of("on", "off") : List.of();
            default -> List.of();
        };
        String typed = args[args.length - 1].toLowerCase(Locale.ROOT);
        return options.stream().filter(option -> option.startsWith(typed)).toList();
    }

    private static void toggleBar(final CommandSender sender) {
        if (!(sender instanceof Player player)) {
            sender.sendMessage(Component.text("genbarはゲーム内のプレイヤーだけが使えます", NamedTextColor.RED));
            return;
        }
        if (VIEWERS.remove(player)) {
            player.hideBossBar(BAR);
            sender.sendMessage(Component.text("生成速度バー: 非表示", NamedTextColor.GRAY));
            return;
        }
        if (VIEWERS.isEmpty()) {
            lastTime = System.nanoTime();
            lastCount = GENERATED.sum();
            show(0.0);
        }
        VIEWERS.add(player);
        player.showBossBar(BAR);
        sender.sendMessage(Component.text("生成速度バー: 表示", NamedTextColor.GREEN));
    }

    private static void reload(final CommandSender sender) {
        try {
            VoxelConfig.reload();
        } catch (Exception e) {
            net.minecraft.server.MinecraftServer.LOGGER.error("[Voxel] could not read voxel.yml, keeping the current settings", e);
            sender.sendMessage(Component.text("voxel.ymlを読めないため、今の設定のままです。詳細はサーバーのログを見てください", NamedTextColor.RED));
            return;
        }
        VoxelConfig config = VoxelConfig.current();
        MoonriseCommon.WORKER_POOL.adjustThreadCount(config.generationThreads());
        sender.sendMessage(Component.text("voxel.ymlを読み直しました｜生成スレッド: " + config.generationThreads(), NamedTextColor.GREEN));
        terrain(sender, config.gpuTerrain() ? "on" : "off");
    }

    private static void terrain(final CommandSender sender, final String value) {
        switch (value) {
            case "on" -> {
                try {
                    GpuDensity.enable();
                } catch (IllegalStateException e) {
                    net.minecraft.server.MinecraftServer.LOGGER.error("[Voxel GPU] could not enable GPU terrain, {}", e.getMessage());
                    sender.sendMessage(Component.text("GPUを使えないため、CPU生成のままです。詳細はサーバーのログを見てください", NamedTextColor.RED));
                    return;
                }
            }
            case "off" -> GpuDensity.disable();
            case "" -> {
            }
            default -> {
                sender.sendMessage(Component.text("使い方: " + USAGE, NamedTextColor.RED));
                return;
            }
        }
        sender.sendMessage(Component.text("GPU地形生成: " + (GpuDensity.enabled() ? "ON" : "OFF"), GpuDensity.enabled() ? NamedTextColor.GREEN : NamedTextColor.YELLOW));
    }

    /** Called every server tick; refreshes the bar at the configured interval while somebody watches it. */
    public static void tick() {
        if (VIEWERS.isEmpty()) {
            return;
        }
        long now = System.nanoTime();
        if (now - lastTime < VoxelConfig.current().genbarSeconds() * 1_000_000_000L) {
            return;
        }
        VIEWERS.removeIf(player -> {
            if (player.isOnline()) {
                player.showBossBar(BAR); // no-op unless the player entity was replaced
                return false;
            }
            player.hideBossBar(BAR);
            return true;
        });
        long count = GENERATED.sum();
        // real elapsed time, so the value stays right when the server lags
        show((count - lastCount) * 1.0E9 / (now - lastTime));
        lastTime = now;
        lastCount = count;
    }

    private static void show(final double perSecond) {
        peak = Math.max(peak, perSecond);
        boolean gpu = GpuDensity.enabled();
        BAR.name(Component.text(String.format(Locale.ROOT, "生成速度: %.1f チャンク/秒（最高 %.1f）｜地形: %s", perSecond, peak, gpu ? "GPU" : "CPU")));
        BAR.progress((float)(perSecond / peak));
        BAR.color(gpu ? BossBar.Color.GREEN : BossBar.Color.BLUE);
    }
}
