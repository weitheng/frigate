/**
 * Live grid layouts with overlapping tiles.
 *
 * 0.18 saved every new tile at y 0 and stacked them only at render time, so an
 * untouched 0.18 layout puts the fourth tile on Birdseye's cell. The grid no
 * longer compacts, so those tiles have to be separated when the layout loads,
 * or the later tile covers Birdseye and swallows its clicks.
 */

import { test, expect } from "../fixtures/frigate-test";
import { LivePage } from "../pages/live.page";
import {
  persistedLayoutKey,
  readLayout,
  seedLayout,
  type LayoutItem,
} from "../helpers/grid-layout";

const GROUP = "outdoor";
const GROUP_CAMERAS = ["birdseye", "front_door", "backyard", "garage"];

// What 0.18's generateLayout saved before any drag: x = (index % 3) * 4, y 0.
const UNTOUCHED_LEGACY_LAYOUT = GROUP_CAMERAS.map((name, index) => ({
  i: name,
  x: (index % 3) * 4,
  y: 0,
  w: 4,
  h: 4,
}));

// The same layout after 0.19 converted it without separating the tiles.
const OVERLAPPING_LAYOUT = GROUP_CAMERAS.map((name, index) => ({
  i: name,
  x: (index % 3) * 32,
  y: 0,
  w: 32,
  h: 72,
}));

function overlappingPairs(layout: LayoutItem[]): string[] {
  return layout.flatMap((a, index) =>
    layout
      .slice(index + 1)
      .filter(
        (b) =>
          a.x < b.x + b.w &&
          b.x < a.x + a.w &&
          a.y < b.y + b.h &&
          b.y < a.y + a.h,
      )
      .map((b) => `${a.i}/${b.i}`),
  );
}

test.describe("Live grid overlapping layouts @critical", () => {
  test.skip(
    ({ frigateApp }) => frigateApp.isMobile,
    "Draggable grid is desktop-only",
  );

  test.beforeEach(async ({ frigateApp }) => {
    await frigateApp.installDefaults({
      config: { camera_groups: { [GROUP]: { cameras: GROUP_CAMERAS } } },
    });
    await frigateApp.goto(`/?group=${GROUP}`);
    await expect(
      new LivePage(frigateApp.page, true).cameraCard("garage").first(),
    ).toBeVisible({ timeout: 10_000 });
  });

  for (const [name, seeded] of [
    ["an untouched 0.18 layout", UNTOUCHED_LEGACY_LAYOUT],
    [
      "a layout 0.19 saved with overlapping tiles",
      { version: 2, naturalAspect: false, layout: OVERLAPPING_LAYOUT },
    ],
  ] as const) {
    test(`birdseye stays clickable after loading ${name}`, async ({
      frigateApp,
    }) => {
      const key = await persistedLayoutKey(frigateApp.page, GROUP);
      await seedLayout(frigateApp.page, key, seeded);
      await frigateApp.page.reload();

      await expect
        .poll(
          async () => {
            const stored = await readLayout(frigateApp.page, key);
            return stored?.layout?.find((item) => item.i === "garage");
          },
          { timeout: 10_000 },
        )
        .toMatchObject({ x: 0, y: 72 });
      const stored = (await readLayout(frigateApp.page, key))!;
      expect(overlappingPairs(stored.layout), "overlapping tiles").toEqual([]);
      expect(stored.layout.find((item) => item.i === "birdseye")).toMatchObject(
        { x: 0, y: 0, w: 32, h: 72 },
      );

      const live = new LivePage(frigateApp.page, true);
      await live.birdseyeTile.click({ timeout: 5_000 });
      await expect(frigateApp.page).toHaveURL(/#birdseye/);
    });
  }

  test("birdseye ticked after a 0.18 layout was saved stays top-left", async ({
    frigateApp,
  }) => {
    // 0.18 appended Birdseye last at (0, 0) but rendered it first
    const cameras = GROUP_CAMERAS.slice(1);
    const seeded = [
      ...cameras.map((name, index) => ({
        i: name,
        x: index * 4,
        y: 0,
        w: 4,
        h: 4,
      })),
      { i: "birdseye", x: 0, y: 0, w: 4, h: 4 },
    ];
    const key = await persistedLayoutKey(frigateApp.page, GROUP);
    await seedLayout(frigateApp.page, key, seeded);
    await frigateApp.page.reload();

    await expect
      .poll(
        async () => {
          const stored = await readLayout(frigateApp.page, key);
          return stored?.layout?.find((item) => item.i === "front_door");
        },
        { timeout: 10_000 },
      )
      .toMatchObject({ x: 0, y: 72 });
    const stored = (await readLayout(frigateApp.page, key))!;
    expect(overlappingPairs(stored.layout), "overlapping tiles").toEqual([]);
    expect(stored.layout.find((item) => item.i === "birdseye")).toMatchObject({
      x: 0,
      y: 0,
    });

    const live = new LivePage(frigateApp.page, true);
    await live.birdseyeTile.click({ timeout: 5_000 });
    await expect(frigateApp.page).toHaveURL(/#birdseye/);
  });

  test("a layout without overlaps keeps its gaps", async ({ frigateApp }) => {
    const layout = [
      { i: "birdseye", x: 0, y: 0, w: 32, h: 72 },
      { i: "front_door", x: 32, y: 40, w: 32, h: 72 },
      { i: "backyard", x: 64, y: 0, w: 32, h: 72 },
      { i: "garage", x: 0, y: 200, w: 32, h: 72 },
    ];
    const key = await persistedLayoutKey(frigateApp.page, GROUP);
    await seedLayout(frigateApp.page, key, {
      version: 2,
      naturalAspect: false,
      layout: layout,
    });
    await frigateApp.page.reload();

    const live = new LivePage(frigateApp.page, true);
    await expect(live.cameraCard("garage").first()).toBeVisible({
      timeout: 10_000,
    });
    await expect(live.birdseyeTile).toBeVisible();
    expect((await readLayout(frigateApp.page, key))?.layout).toEqual(layout);
  });
});

test.describe("Live grid overlapping layouts on mobile @critical @mobile", () => {
  test("a group with Birdseye keeps its slot in the static list", async ({
    frigateApp,
  }) => {
    test.skip(!frigateApp.isMobile, "Mobile-only");

    await frigateApp.installDefaults({
      config: { camera_groups: { [GROUP]: { cameras: GROUP_CAMERAS } } },
    });
    await frigateApp.goto(`/?group=${GROUP}`);
    const live = new LivePage(frigateApp.page, false);
    await expect(live.cameraCard("garage").first()).toBeVisible({
      timeout: 10_000,
    });

    // the static list never reads a stored layout, so nothing can cover Birdseye
    await expect(frigateApp.page.locator(".react-grid-item")).toHaveCount(0);
    await expect(
      frigateApp.page.locator(
        "#pageRoot .aspect-video:not([data-camera]):not(:has([data-camera]))",
      ),
    ).toBeVisible();
  });
});
