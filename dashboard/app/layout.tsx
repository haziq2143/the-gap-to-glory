import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "The Gap to Glory — Manchester United title readiness",
  description:
    "A probabilistic simulator of Manchester United's return to Premier League title contention: how far away the title is, and what would have to change.",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
