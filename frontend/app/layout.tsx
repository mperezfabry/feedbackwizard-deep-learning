import type { Metadata } from "next";
import { Caveat, Inter } from "next/font/google";
import "./globals.css";

const inter = Inter({ subsets: ["latin"], variable: "--font-ui" });
const caveat = Caveat({ subsets: ["latin"], variable: "--font-hand" }); // "teacher's pen" markups

export const metadata: Metadata = {
  title: "FeedbackWizard",
  description: "Live grading of scanned student work",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={`${inter.variable} ${caveat.variable}`}>
      <body>{children}</body>
    </html>
  );
}
