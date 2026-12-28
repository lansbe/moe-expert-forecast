import SwiftUI
import AppKit

@main struct MakeIcon {
    @MainActor static func main() throws {
        let folder = URL(fileURLWithPath: CommandLine.arguments[1])
        for n in [16,32,128,256,512] {
            for k in [1,2] {
                let size = CGFloat(n*k)
                let tile = ZStack {
                    RoundedRectangle(cornerRadius: 0.186*size,style:.continuous)
                        .fill(LinearGradient(colors:[Color(red:0.10,green:0.25,blue:0.32),.ground],startPoint:.topLeading,endPoint:.bottomTrailing))
                        .overlay(RoundedRectangle(cornerRadius: 0.186*size,style:.continuous)
                            .stroke(Color.white.opacity(0.16),lineWidth:0.005*size))
                        .shadow(color:Color.black.opacity(0.25),radius:size*0.026,y:size*0.015)
                    Glyph().padding(size*0.015)
                }.frame(width:size*0.82,height:size*0.82).frame(width:size,height:size)
                let renderer = ImageRenderer(content:tile)
                renderer.scale=1
                let png=NSBitmapImageRep(cgImage:renderer.cgImage!).representation(using:.png,properties:[:])!
                let suffix=k==2 ? "@2x" : ""
                try png.write(to:folder.appendingPathComponent("icon_\(n)x\(n)\(suffix).png"))
            }
        }
    }
}
