import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "The Gap to Glory — Kesiapan Manchester United menuju gelar",
  description:
    "Simulator probabilistik kembalinya Manchester United ke persaingan gelar Premier League: seberapa jauh jaraknya, dan apa yang harus berubah.",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="id">
      <body>{children}</body>
    </html>
  );
}
