/** @type {import('next').NextConfig} */
const nextConfig = {
  // Fully static export: the dashboard is a set of pre-computed JSON files plus
  // a little client-side arithmetic. No Python process, no API routes.
  output: "export",
  images: { unoptimized: true },
  trailingSlash: true,
  // Next 16 writes an AGENTS.md into the project on `next dev`. This repo has
  // its own documentation; keep the tree free of generated agent rules.
  agentRules: false,
};

export default nextConfig;
