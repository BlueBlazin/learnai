import { createContext, type ReactNode, useContext } from "react";
import { Notice } from "@/components/app/notice";
import { LoadingLines } from "@/components/app/states";
import { useTrackAsset } from "@/lib/api/queries";
import { AssetFigureContext, type AssetFigureProps } from "./asset-figure-context";
import { Figure, SvgFigureBody } from "./figure";
import { svgFromDataUrl } from "./svg-sanitize";

const TrackIdContext = createContext<string | null>(null);

/**
 * A figure whose drawing is a file in a track's `assets/` directory, fetched
 * through the backend as a `data:` URL: SVG is sanitized and inlined, PNG is an
 * image. While loading or when the file cannot be served, the numbered caption
 * still stands, so the text around it keeps its references.
 */
function TrackAssetFigure({ path, number, alt, caption }: AssetFigureProps) {
  const asset = useTrackAsset(useContext(TrackIdContext), path);
  const svg = asset.data ? svgFromDataUrl(asset.data) : null;
  return (
    <Figure number={number} caption={caption}>
      {asset.error ? (
        <Notice>The figure could not be loaded: {asset.error.message}</Notice>
      ) : !asset.data ? (
        <LoadingLines lines={3} />
      ) : svg !== null ? (
        <SvgFigureBody source={svg} label={alt} />
      ) : (
        <img src={asset.data} alt={alt} />
      )}
    </Figure>
  );
}

/**
 * Lets the prose inside it show a track's figures: `![caption](assets/x.svg)`
 * in a module primer resolves against that track's `assets/` directory.
 */
export function TrackFigures({ trackId, children }: { trackId: string; children: ReactNode }) {
  return (
    <TrackIdContext value={trackId}>
      <AssetFigureContext value={TrackAssetFigure}>{children}</AssetFigureContext>
    </TrackIdContext>
  );
}
