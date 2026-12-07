import { defineConfig } from "astro/config";
import { unified } from "@astrojs/markdown-remark";
import starlight from "@astrojs/starlight";
import rehypeKatex from "rehype-katex";
import rehypeMermaid from "rehype-mermaid";
import remarkMath from "remark-math";

export default defineConfig({
  markdown: {
    processor: unified({
      remarkPlugins: [remarkMath],
      rehypePlugins: [rehypeKatex, [rehypeMermaid, { strategy: "img-svg" }]],
    }),
    syntaxHighlight: {
      excludeLangs: ["mermaid"],
    },
  },
  integrations: [
    starlight({
      title: "ESCAPES",
      description: "Backend and AC power-flow algorithm documentation.",
      customCss: ["katex/dist/katex.min.css"],
      sidebar: [
        { label: "Overview", link: "/" },
        { label: "Backend", items: [{ autogenerate: { directory: "backend" } }] },
        {
          label: "Algorithms",
          items: [{ autogenerate: { directory: "algorithms" } }],
        },
      ],
    }),
  ],
});
