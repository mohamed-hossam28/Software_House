import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Software House",
  description: "Build an app from a prompt and follow every stage.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return <html lang="en"><body>{children}</body></html>;
}
